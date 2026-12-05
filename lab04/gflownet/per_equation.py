"""One observation-free policy per equation, with the original FlowPolicy.draw."""
import argparse
import json
import math

import torch
from torch import nn

from .policy import FlowPolicy
from .protocol import CFG, DRAWS, RESULTS, SEED, cases
from .terminal_reward import AdaptiveBaseline, score_function

DEST = RESULTS/'per_equation_dag'
UPDATES = 1000
MODES = ('rmse','j')


class IndividualPolicy(FlowPolicy):
    def __init__(self):
        super().__init__()
        width = self.sources.embedding_dim
        self.register_buffer('context_zero', self.sources.weight.new_zeros(width))
        # Match the original initial log Z at zero input; there is one Z per equation.
        value = self.log_z(self.context_zero).detach().squeeze()
        del self.encoder
        del self.log_z
        self.log_z = nn.Parameter(value)

    def sample(self, schema, **options):
        return self.draw(self.context_zero, schema, **options)


def schema_for(task):
    return {key:task[key] for key in ('inputs','outputs','parameter_names')}


def penalized_targets(log_rewards, sizes, size_factor):
    if not 0 < size_factor <= 1:
        raise ValueError('size_factor must be in (0, 1]')
    if size_factor == 1:
        return log_rewards
    log_factor = math.log(size_factor)
    return [r + (n-1)*log_factor for r,n in zip(log_rewards,sizes,strict=True)]


def train(mode, case_index, policy_type=IndividualPolicy, destination=DEST, size_factor=1., edge_weight=None, task=None):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    if task is None:
        task = cases()[1][case_index]
    schema = schema_for(task)
    model = policy_type()
    score = score_function(task, mode, edge_weight=edge_weight)
    baseline = AdaptiveBaseline()
    optimizer = torch.optim.Adam(model.parameters(),lr=CFG.learning_rate)
    history = []
    for step in range(1,UPDATES+1):
        paths, scores, sizes = [], [], []
        for _ in range(DRAWS):
            graph, forward, backward, _ = model.sample(schema)
            paths.append(forward-backward)
            scores.append(score(graph))
            sizes.append(len(graph.nodes))
        targets = penalized_targets(baseline.log_rewards(scores), sizes, size_factor)
        residual = model.log_z + torch.stack(paths) - model.log_z.new_tensor(targets)
        loss = residual.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step, tb_loss=loss.item(), valid=sum(r>0 for r in scores), paths=DRAWS))
    folder = destination/mode/task['name']
    folder.mkdir(exist_ok=True,parents=True)
    torch.save(model.state_dict(),folder/'model.pt')
    (folder/'history.json').write_text(json.dumps(history,allow_nan=False)+'\n')
    print(mode,task['name'],step,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=MODES)
    parser.add_argument('case_index',type=int,choices=range(6))
    args = parser.parse_args()
    train(args.mode,args.case_index)
