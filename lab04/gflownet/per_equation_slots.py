"""Per-equation, observation-free policies on connected expression skeletons."""
import argparse
from functools import lru_cache
import json
import math

import numpy as np
import torch
from torch import nn

from .compare import without_answers
from .protocol import CFG, DRAWS, RESULTS, SEED, cases, evaluator
from .terminal_reward import AdaptiveBaseline
from lab4_core.network.graph import Graph, INPUTS, NODE_START, WEIGHT_START

OPS = ('ADD','SUB','MUL','DIV','SCALE','SQUARE','LOG','SIN','NEG','ID')
BINARY_OPS = {'ADD','SUB','MUL','DIV'}
LEAVES = (INPUTS.index('x'), INPUTS.index('y'), len(INPUTS), len(INPUTS)+1)
PARAMETERS = (WEIGHT_START, WEIGHT_START+1)
BASE_EXPAND = .6
DEST = RESULTS/'per_equation'
UPDATES = 1000


def choice(logits):
    logp = logits.log_softmax(-1)
    index = int(torch.multinomial(logp.detach().exp(), 1).item())
    return index, logp[index]


def can_scale(path, operators, scales):
    for depth, side in enumerate(path):
        ancestor = path[:depth]
        op = operators[ancestor]
        if op in ('SCALE','SQUARE','LOG','SIN') or (op == 'DIV' and side == 1):
            return False
        if op == 'MUL':
            sibling = ancestor+(1-side,)
            if any(s[:depth+1] == sibling for s in scales):
                return False
    return True


def executable(operators, leaves, parameters):
    """Intern identical subexpressions and preserve ordered argument ports."""
    keys = dict(leaves)
    nodes, index = [], {}
    for path in sorted(operators, key=lambda p:(-len(p), p)):
        op = operators[path]
        a = keys[path+(0,)]
        b = keys[path+(1,)] if op in BINARY_OPS else parameters.get(path,-1)
        if op in ('ADD','MUL') and b < a:
            a,b = b,a
        term = (op,a,b)
        if term not in index:
            index[term] = NODE_START+len(nodes)
            nodes.append(term)
        keys[path] = index[term]
    return Graph(tuple(nodes),(keys[()],))


def log_prior(nodes, slots, scales):
    # Ordered branching grammar; SCALE has one expression child and one coefficient.
    return (nodes*math.log(BASE_EXPAND/len(OPS))
            + slots*math.log((1-BASE_EXPAND)/len(LEAVES)) - scales*math.log(len(PARAMETERS)))


class ExpressionPolicy(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.root = nn.Parameter(torch.zeros(width))
        self.token = nn.Embedding(2*len(OPS),width)
        self.child = nn.GRUCell(width,width)
        self.state = nn.Sequential(nn.Linear(2*width+2,width),nn.Tanh())
        self.stop = nn.Linear(width,2)
        nn.init.constant_(self.stop.bias[0:1], -.9)
        self.expand = nn.Linear(2*width,len(OPS))
        self.bind_leaf = nn.Linear(2*width,len(LEAVES))
        self.bind_parameter = nn.Linear(2*width,len(PARAMETERS))
        self.log_z = nn.Parameter(torch.zeros(()))

    def draw(self):
        holes = {():self.root}
        operators, scales, frontier = {}, {}, set()
        pooled = torch.zeros_like(self.root)
        log_f = self.root.new_zeros(())
        log_b = 0.
        trace = []
        while True:
            paths = sorted(holes)
            slots = torch.stack([holes[p] for p in paths])
            sizes = self.root.new_tensor([math.log1p(len(operators)), math.log(len(paths))])
            h = self.state(torch.cat((slots.mean(0), pooled/max(1,len(operators)), sizes)))
            logits = self.stop(h)
            action, lp = choice(logits)  # 0 = STOP; 1 = GENERATE. Both always legal.
            log_f = log_f+lp
            trace.append(float(logits.detach().softmax(-1)[0]))
            joined = torch.cat((slots,h.expand_as(slots)), dim=-1)
            if action == 0:
                # Output arguments are part of the terminal action, with one predecessor.
                leaves, params = {}, {}
                for p, scores in zip(paths,self.bind_leaf(joined),strict=True):
                    i, lp = choice(scores)
                    leaves[p] = LEAVES[i]
                    log_f = log_f+lp
                for p in sorted(scales):
                    i, lp = choice(self.bind_parameter(torch.cat((scales[p],h))))
                    params[p] = PARAMETERS[i]
                    log_f = log_f+lp
                graph = executable(operators, leaves, params)
                prior = log_prior(len(operators),len(holes),len(scales))
                return graph, log_f, log_b, prior, trace

            scores = self.expand(joined)
            mask = torch.ones_like(scores,dtype=torch.bool)
            mask[:,OPS.index('SCALE')] = torch.tensor([can_scale(p,operators,scales) for p in paths])
            item, lp = choice(scores.masked_fill(~mask,-torch.inf).flatten())
            slot, token = divmod(item,len(OPS))
            p, op = paths[slot], OPS[token]
            parent = holes.pop(p)
            operators[p] = op
            if op == 'SCALE':
                scales[p] = parent
            arity = 2 if op in BINARY_OPS else 1
            children = self.child(self.token.weight[2*token:2*token+arity], parent.expand(arity,-1))
            for side in range(arity):
                holes[p+(side,)] = children[side]
            pooled = pooled+children[0]
            if p:
                frontier.discard(p[:-1])
            frontier.add(p)
            log_b -= math.log(len(frontier))
            log_f = log_f+lp


def reward_function(task, mode):
    judge = evaluator(without_answers(task))
    @lru_cache(maxsize=2048)
    def base(graph):
        if mode == 'rmse':
            quality, _ = judge.quality(graph)
            return 0. if quality is None else 1/(1+math.sqrt(quality[1]))
        score = judge.evaluate(graph,use_reference=False)
        return 1/(1+math.sqrt(max(0.,score['J']))) if score['valid'] else 0.
    return base


def train(case_index, mode):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    task = cases()[1][case_index]
    policy = ExpressionPolicy()
    score = reward_function(task,mode)
    baseline = AdaptiveBaseline()
    optimizer = torch.optim.Adam(policy.parameters(),lr=CFG.learning_rate)
    folder = DEST/mode/task['name']
    folder.mkdir(parents=True,exist_ok=True)
    history = []
    for step in range(1,UPDATES+1):
        residuals, rewards, lengths = [], [], []
        for _ in range(DRAWS):
            graph, forward, backward, prior, trace = policy.draw()
            rewards.append(score(graph))
            lengths.append(len(trace)-1)
            residuals.append(policy.log_z+forward-backward-prior)
        gaps = torch.stack(residuals)-policy.root.new_tensor(baseline.log_rewards(rewards))
        loss = gaps.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step,loss=loss.item(),valid=sum(r>0 for r in rewards),
                            mean_size=float(np.mean(lengths)), max_size=max(lengths)))
    torch.save(policy.state_dict(),folder/'model.pt')
    (folder/'history.json').write_text(json.dumps(history,allow_nan=False)+'\n')
    print(mode,task['name'],history[-1],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('rmse','j_data'))
    parser.add_argument('case_index',type=int,choices=range(6))
    args = parser.parse_args()
    train(args.case_index,args.mode)
