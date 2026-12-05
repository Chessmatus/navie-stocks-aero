"""Change only the edge coefficient inside the student's full J."""
import argparse

from .gnn import GraphPolicy, PreLog1pGraphPolicy
from .per_equation import train
from .protocol import CFG, RESULTS

ROOT = RESULTS/'gnn_j_complexity'/'no_literals'
WEIGHTS = (CFG.lambda_edges, .02, .2)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('edge_weight',type=float,choices=WEIGHTS)
    parser.add_argument('case_index',type=int,choices=range(6))
    parser.add_argument('--without-log1p', action='store_true', help='Reproduce the previous grammar')
    args = parser.parse_args()
    policy = PreLog1pGraphPolicy if args.without_log1p else GraphPolicy
    destination = ROOT if args.without_log1p else ROOT/'log1p'
    train('j', args.case_index, policy, destination/str(args.edge_weight), edge_weight=args.edge_weight)
