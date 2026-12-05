"""Bottom-up GFlowNet on sets of distinct typed subexpressions."""
import hashlib
import math
import numpy as np
import torch
from torch import nn
from .protocol import CFG
from .log1p import executable_graph
from lab4_core.network.graph import BINARY, INPUTS, NODE_START, OPS, WEIGHT_START
from lab4_core.network.unet_gru import TableRowMLP

OP = {name:i for i,name in enumerate(OPS)}
COMMUTATIVE = {'ADD','MUL'}


class GraphState:
    def __init__(self, case, limit, *, allow_literals=True, operations=OPS):
        self.operations = operations
        self.outputs = len(case['outputs'])
        self.limit = limit
        self.sources = sorted(INPUTS.index(i) for i in case['inputs'])
        if allow_literals:
            self.sources.extend((len(INPUTS), len(INPUTS)+1))
        self.weights = list(range(WEIGHT_START,WEIGHT_START+len(case['parameter_names'])))
        self.keys = self.sources+self.weights
        self.nodes = {}
        self.arguments = set()
        self.sinks = set()
        self.dependent = set(self.weights)

    def add(self, op, a, b=-1):
        if op in COMMUTATIVE and b<a:
            a,b=b,a
        action = (op,a,b)
        assert action not in self.arguments
        key = NODE_START + int.from_bytes(hashlib.blake2b(str(action).encode(),digest_size=16).digest(),'big')
        assert key not in self.nodes
        self.arguments.add(action)
        self.nodes[key] = action
        self.sinks.difference_update((a,b))
        self.sinks.add(key)
        if a in self.dependent or b in self.dependent:
            self.dependent.add(key)
        self.keys = sorted((*self.keys,key))
        return key

    def legal(self):
        """Matrices indexed by canonical argument order. Enforce a finishable node budget."""
        if len(self.nodes)==self.limit:
            return {}
        keys=self.keys
        n=len(keys)
        index={key:i for i,key in enumerate(keys)}
        not_param=np.array([k not in self.weights for k in keys])
        independent=np.array([k not in self.dependent for k in keys])
        sink=np.array([k in self.sinks for k in keys],dtype=int)
        remaining=self.limit-len(self.nodes)-1
        count=len(self.sinks)+1
        unary_ok=abs(count-sink-self.outputs)<=remaining
        distinct_sinks=sink[:,None]+sink[None,:]-np.diag(sink)
        binary_ok=abs(count-distinct_sinks-self.outputs)<=remaining
        zero=index.get(len(INPUTS))
        actions={}
        for op in self.operations:
            if op == 'STOP':
                continue
            first=not_param.copy()
            if op in {'SCALE','LOG','SQUARE','SIN'}:
                first &= independent
            if op == 'LOG1P':
                first &= np.array([key < len(INPUTS) for key in keys])
            if op=='LOG' and zero is not None:
                first[zero]=False
            if op in BINARY:
                second=~not_param if op=='SCALE' else not_param.copy()
                if op=='DIV':
                    second &= independent
                    if zero is not None:
                        second[zero]=False
                allowed=first[:,None] & second[None,:] & binary_ok
                if op=='MUL':
                    allowed &= independent[:,None] | independent[None,:]
                if op in COMMUTATIVE:
                    allowed=np.triu(allowed)
            else:
                allowed=(first & unary_ok)[:,None]
            actions[op]=allowed
        for op,a,b in self.arguments:
            actions[op][index[a],index[b] if b>=0 else 0]=False
        return {op:mask for op,mask in actions.items() if mask.any()}

    graph_factory = staticmethod(executable_graph)

    def as_graph(self, roots):
        # The serialization may use any topological insertion order.
        idx={k:k for k in self.sources+self.weights}
        nodes=[]
        for k,(op,a,b) in self.nodes.items():
            idx[k]=NODE_START+len(nodes)
            nodes.append((op,idx[a],idx[b] if b>=0 else -1))
        return self.graph_factory(tuple(nodes),tuple(idx[k] for k in roots))


def choose(logits, mask, greedy, target=None, entropies=None):
    ids=np.flatnonzero(mask)
    if target is not None and target not in ids:
        raise ValueError('Replay action is outside the forward support.')
    if len(ids)==1:
        if entropies is not None:
            entropies.append(logits.new_zeros(()))
        return int(ids[0]), logits.new_zeros(())
    idx=torch.from_numpy(ids)
    values=logits[idx].log_softmax(0)
    if entropies is not None:
        entropies.append(-(values.exp()*values).sum())
    if target is not None:
        return target, values[np.searchsorted(ids, target)]
    item=values.argmax() if greedy else torch.multinomial(values.detach().exp(),1)[0]
    return int(ids[item.item()]),values[item]


class FlowPolicy(nn.Module):
    state_type = GraphState
    operations = OPS
    allow_literals = True  # Historical conditional training reproduces the student grammar.

    def __init__(self, width=64, limit=CFG.max_ops):
        super().__init__()
        self.limit=limit
        self.op_index = {op:i for i, op in enumerate(self.operations)}
        self.encoder=TableRowMLP(width, CFG.table_layers)
        self.sources=nn.Embedding(NODE_START,width)
        self.ops=nn.Embedding(len(self.operations),width)
        self.compose=nn.Sequential(nn.Linear(3*width,width),nn.Tanh())
        self.state=nn.Sequential(nn.Linear(2*width+2,width),nn.Tanh())
        self.op_head=nn.Linear(width,len(self.operations))
        self.first=nn.Linear(2*width,width)
        self.second=nn.Linear(3*width,width)
        self.root_query=nn.GRUCell(width,width)
        self.log_z=nn.Linear(width,1)
        self.scale=math.sqrt(width)

    def encode_nodes(self, state, reps):
        matrix = torch.stack([reps[key] for key in state.keys])
        return matrix, matrix.mean(0)

    def new_node(self, op_vec, first_vec, second_vec):
        return self.compose(torch.cat((op_vec,first_vec,second_vec)))

    def draw(self, context, case, greedy=False, sampling_temperature=1., replay=None, entropies=None,
             stop_trace=None):
        state=self.state_type(case,self.limit,allow_literals=self.allow_literals, operations=self.operations)
        reps={key:self.sources.weight[key] for key in state.keys}
        log_pf=context.new_zeros(())
        log_pb=0.
        trajectory=[]
        # Map topological node IDs in a recorded graph back to canonical state keys.
        recorded_keys = {key:key for key in state.keys} if replay is not None else {}
        while True:
            keys=state.keys
            matrix,pooled=self.encode_nodes(state,reps)
            counts=context.new_tensor([len(state.nodes)/self.limit,len(state.sinks)/self.limit])
            h=self.state(torch.cat((context,pooled,counts)))
            masks=state.legal()
            allowed=[op in masks for op in self.operations]
            allowed[self.op_index['STOP']]=len(state.sinks)==state.outputs
            target_op = target_first = target_second = None
            if replay is not None:
                t = len(trajectory)
                if t == len(replay.nodes):
                    target_op = self.op_index['STOP']
                else:
                    name, first, second = replay.nodes[t]
                    target_op = self.op_index[name]
                    if first not in recorded_keys or (second >= 0 and second not in recorded_keys):
                        raise ValueError("Replay operand is unavailable in the current grammar.")
                    target_first = keys.index(recorded_keys[first])
                    if second >= 0:
                        target_second = keys.index(recorded_keys[second])
            logits = self.op_head(h)/sampling_temperature
            op_id, logp=choose(logits,allowed,greedy,target_op,entropies)
            op=self.operations[op_id]
            if stop_trace is not None:
                mask = torch.as_tensor(allowed, device=logits.device)
                detached = logits.detach()
                effective = detached.masked_fill(~mask, -torch.inf).softmax(0)
                stop = self.op_index['STOP']
                stop_trace.append(dict(step=len(state.nodes), sinks=len(state.sinks),
                                       allowed=allowed[stop], options=sum(allowed), action=op,
                                       p_stop=effective[stop].item(),
                                       p_unmasked=detached.softmax(0)[stop].item()))
            log_pf=log_pf+logp
            if op=='STOP':
                # Ordered bindings to named outputs; each terminal has a unique pre-STOP state.
                roots=[]
                free=set(state.sinks)
                query=h
                while free:
                    target_root = (keys.index(recorded_keys[replay.roots[len(roots)]])
                                   if replay is not None else None)
                    i,logp=choose(matrix@query/(self.scale*sampling_temperature),
                                  [key in free for key in keys],greedy,target_root,
                                  entropies if len(free)>1 else None)
                    log_pf=log_pf+logp
                    roots.append(keys[i])
                    free.remove(keys[i])
                    query=self.root_query(matrix[i],query)
                return state.as_graph(roots),log_pf,log_pb,trajectory
            op_vec=self.ops.weight[op_id]
            candidates=masks[op]
            query=self.first(torch.cat((h,op_vec)))
            i,logp=choose(matrix@query/(self.scale*sampling_temperature),candidates.any(1),greedy,target_first,entropies)
            log_pf=log_pf+logp
            a=keys[i]
            b=-1
            second_vec=torch.zeros_like(h)
            if op in BINARY:
                query=self.second(torch.cat((h,op_vec,matrix[i])))
                j,logp=choose(matrix@query/(self.scale*sampling_temperature),candidates[i],greedy,target_second,entropies)
                log_pf=log_pf+logp
                b=keys[j]
                second_vec=matrix[j]
            key=state.add(op,a,b)
            if replay is not None:
                recorded_keys[NODE_START+len(trajectory)] = key
            reps[key]=self.new_node(op_vec,matrix[i],second_vec)
            # Each sink can be removed, and each deletion gives a distinct legal parent.
            log_pb-=math.log(len(state.sinks))
            trajectory.append((op,str(a),str(b),len(state.sinks)))
