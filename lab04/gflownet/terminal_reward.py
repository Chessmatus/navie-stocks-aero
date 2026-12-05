"""Conditional TB with the terminal reward transform of GFN-SR (eq. 5)."""
import argparse
from functools import lru_cache
import heapq
import json
import math

import numpy as np
import torch

from .compare import without_answers
from .policy import FlowPolicy
from .protocol import CFG, DRAWS, RESULTS, SEED, cases, evaluator
from data.loader import contexts

GAMMA = 0.9
ALPHA = 0.9
QUEUE_SIZE = 64
FLOOR = 1e-12


class AdaptiveBaseline:
    def __init__(self):
        self.value = None
        self.top = []

    def log_rewards(self, vanilla):
        # Invalid terminals have zero base utility and a fixed positive reward for log-TB.
        baseline = self.value if self.value is not None else sum(vanilla)/len(vanilla)
        result = [
            math.log(max(FLOOR, r*(1 - GAMMA + GAMMA*r/baseline))) if r else math.log(FLOOR)
            for r in vanilla
        ]
        for r in vanilla:
            if len(self.top) < QUEUE_SIZE:
                heapq.heappush(self.top, r)
            elif r > self.top[0]:
                heapq.heapreplace(self.top, r)
        if baseline > 0:
            self.value = ALPHA*baseline + (1 - ALPHA)*sum(self.top)/len(self.top)
        return result


def score_function(task, mode, edge_weight=None):
    if edge_weight is not None and mode != 'j':
        raise ValueError('edge_weight applies to the full J criterion')
    judge = evaluator(without_answers(task) if mode == 'rmse' else task, edge_weight=edge_weight)
    @lru_cache(maxsize=512)
    def score(graph):
        if mode == 'rmse':
            quality, _ = judge.quality(graph)
            return 0. if quality is None else 1/(1 + math.sqrt(quality[1]))
        record = judge.evaluate(graph)
        return 1/(1 + math.sqrt(max(0., record['J']))) if record['valid'] else 0.
    return score


def train(mode):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    training, _ = cases()
    scores = [score_function(task, mode) for task in training]
    baselines = [AdaptiveBaseline() for _ in training]
    policy = FlowPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=CFG.learning_rate)
    history = []
    num_paths = len(training)*DRAWS
    for step in range(1, 1001):
        tables = torch.from_numpy(contexts(training, CFG.context_rows, rng))
        optimizer.zero_grad(set_to_none=True)
        squared_error = 0.
        valid = 0
        for start in range(0, len(training), 4):
            ctx = policy.encoder(tables[start:start+4])
            residuals = []
            for idx, h in enumerate(ctx, start):
                trajectories, rewards = [], []
                for _ in range(DRAWS):
                    g, forward, backward, _ = policy.draw(h, training[idx])
                    trajectories.append(forward - backward)
                    rewards.append(scores[idx](g))
                valid += sum(r > 0 for r in rewards)
                targets = h.new_tensor(baselines[idx].log_rewards(rewards))
                residuals.append(policy.log_z(h) + torch.stack(trajectories) - targets)
            loss = torch.cat(residuals).square().sum()/num_paths
            loss.backward()
            squared_error += loss.item()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step, tb_loss=squared_error, valid=valid, paths=num_paths))
        if step == 1 or step % 100 == 0:
            print(mode, history[-1], flush=True)
    folder = RESULTS/'terminal_reward'/mode
    folder.mkdir(exist_ok=True, parents=True)
    torch.save(policy.state_dict(), folder/'model.pt')
    (folder/'history.json').write_text(json.dumps(history, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reward', choices=['rmse', 'j'])
    train(parser.parse_args().reward)
