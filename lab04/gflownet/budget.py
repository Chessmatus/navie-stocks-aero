"""Longer uninterrupted training; preset snapshots, identical budgets on both sides."""
import argparse

import torch

from .protocol import RESULTS
from . import train_flow, train_rl

CHECKPOINTS = (210, 420, 840)
STUDY = RESULTS / 'budget'
# Each seed uses its own validation selection among one greedy + 32 draws.
DRAW_SEEDS = (10017, 11017, 12017, 13017, 14017)


def fit(method):
    original = torch.load(RESULTS/f'{method}.pt', weights_only=True)

    def snapshot(step, model):
        if step not in CHECKPOINTS:
            return
        state = model.state_dict()
        if step == CHECKPOINTS[0]:
            assert all(torch.equal(tensor, original[name]) for name, tensor in state.items()), (
                'The first snapshot differs from the original run.'
            )
        directory = STUDY / str(step)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(state, directory/f'{method}.pt')

    directory = STUDY / str(CHECKPOINTS[-1])
    directory.mkdir(parents=True, exist_ok=True)
    trainer = train_flow if method == 'flow' else train_rl
    trainer.main(rounds=60, output=directory, checkpoint=snapshot)


def evaluate(steps=CHECKPOINTS):
    from .compare import main as compare
    for step in steps:
        for seed in DRAW_SEEDS:
            directory = STUDY/str(step)
            output = directory/f'draw_{seed}'
            output.mkdir(exist_ok=True)
            compare(directory, output, seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['flow', 'reinforce', 'evaluate'])
    parser.add_argument('--steps', type=int, nargs='+', choices=CHECKPOINTS, default=CHECKPOINTS)
    args = parser.parse_args()
    action = args.action
    if action == 'evaluate':
        evaluate(args.steps)
    else:
        fit(action)
