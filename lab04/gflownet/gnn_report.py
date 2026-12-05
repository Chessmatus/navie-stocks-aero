"""Assess individual GNN checkpoints against the corresponding saved control."""
import argparse

from .gnn import DEST, GraphPolicy, HistoricalGraphPolicy, run_folder
from .per_equation import DEST as BASELINE
from .per_equation_report import main

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size-factor',type=float,default=1.)
    parser.add_argument('--with-literals', action='store_true')
    args = parser.parse_args()
    factor = args.size_factor
    reference = BASELINE if factor == 1 else DEST
    policy = HistoricalGraphPolicy if args.with_literals else GraphPolicy
    destination = run_folder(factor)
    if not args.with_literals:
        destination = destination/'no_literals'/'log1p'
        if factor != 1:
            reference = DEST/'no_literals'/'log1p'
    main(policy, destination, reference, 'baseline_median_test_mse')
