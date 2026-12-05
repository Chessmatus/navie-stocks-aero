"""Edge-aware forward policy for the unchanged per-equation DAG experiment."""
import argparse

import numpy as np
import torch
from torch import nn

from .per_equation import IndividualPolicy, MODES, train
from .policy import COMMUTATIVE, OPS
from .protocol import RESULTS

DEST = RESULTS/'per_equation_gnn'


def run_folder(size_factor):
    if not 0 < size_factor <= 1:
        raise ValueError('size_factor must be in (0, 1]')
    if size_factor == 1:
        return DEST
    return RESULTS/'gnn_size_penalty'/str(float(size_factor))


def adjacency(state):
    """Return incoming sums by argument role, followed by the three reverse relations."""
    n = len(state.keys)
    idx = {k:i for i,k in enumerate(state.keys)}
    edges = np.zeros((3,n,n),dtype=np.float32)
    for target,(op,a,b) in state.nodes.items():
        for port,source in enumerate((a,b)):
            if source >= 0:
                relation = 0 if op in COMMUTATIVE else port+1
                edges[relation,idx[target],idx[source]] += 1
    return torch.from_numpy(np.concatenate((edges,edges.transpose(0,2,1))))


class GraphPolicy(IndividualPolicy):
    operations = (*OPS, 'LOG1P')
    allow_literals = False

    def __init__(self):
        super().__init__()
        del self.compose
        width = self.sources.embedding_dim
        self.sink_flag = nn.Parameter(torch.zeros(width))
        self.messages = nn.ModuleList(nn.Linear(6*width,width) for _ in range(2))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(2))
        self.attention = nn.Linear(width,1,bias=False)

    def new_node(self, op_vec, first_vec, second_vec):
        # Each state is encoded from its actual edges, independently of its creation history.
        return op_vec

    def encode_nodes(self, state, reps):
        x = torch.stack([reps[k] for k in state.keys])
        is_sink = x.new_tensor([k in state.sinks for k in state.keys]).unsqueeze(1)
        x = x + is_sink*self.sink_flag
        edges = adjacency(state).to(x)
        for update,norm in zip(self.messages,self.norms):
            neighbors = (edges @ x).transpose(0,1).reshape(len(state.keys),-1)
            x = norm(x + update(neighbors).tanh())
        weights = self.attention(x).softmax(0)
        return x, (weights*x).sum(0)


class PreLog1pGraphPolicy(GraphPolicy):
    operations = OPS


class HistoricalGraphPolicy(PreLog1pGraphPolicy):
    allow_literals = True


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=MODES)
    parser.add_argument('case_index',type=int,choices=range(6))
    parser.add_argument('--size-factor',type=float,default=1.,help='Terminal reward multiplier per additional operation')
    parser.add_argument('--with-literals', action='store_true', help='Reproduce historical literal-enabled runs')
    args=parser.parse_args()
    policy = HistoricalGraphPolicy if args.with_literals else GraphPolicy
    destination = run_folder(args.size_factor)
    if not args.with_literals:
        destination = destination/'no_literals'/'log1p'
    train(args.mode,args.case_index,policy,destination,args.size_factor)
