"""Sample ten terminal DAGs per held-out task, group repeats, and render the gallery."""
from dataclasses import asdict
import hashlib
import json

import numpy as np
import torch

from .compare import assess, without_answers
from .hybrid_report import student_results
from .policy import COMMUTATIVE, FlowPolicy
from .protocol import CFG, RESULTS, SEED, cases, evaluator
from data.loader import contexts
from .log1p import executable_graph
from lab4_core.network.graph import NODE_START

N_SAMPLES = 10
MODES = ('rmse', 'j')


def structure_key(graph):
    """Canonical on FlowPolicy DAGs, which share every repeated subexpression."""
    keys = {i:f's{i}' for i in range(NODE_START)}
    for i, (op, a, b) in enumerate(graph.nodes, NODE_START):
        args = [keys[a]] + ([keys[b]] if b >= 0 else [])
        if op in COMMUTATIVE:
            args.sort()
        keys[i] = hashlib.sha256(json.dumps([op, *args]).encode()).hexdigest()
    return tuple(keys[i] for i in graph.roots)


@torch.no_grad()
def sample(policy, public, seed):
    torch.manual_seed(seed)
    ctx = policy.encoder(torch.from_numpy(contexts([public], CFG.context_rows)))[0]
    groups = {}
    for draw in range(1, N_SAMPLES + 1):
        g = policy.draw(ctx, public, greedy=False, sampling_temperature=1.)[0]
        row = groups.setdefault(structure_key(g), dict(graph=asdict(g), draws=[]))
        row['draws'].append(draw)
    return sorted(groups.values(), key=lambda v:(-len(v['draws']), v['draws'][0]))


def assess_samples(records, tasks):
    students = student_results()
    # Draws and counts are fixed before any task's test data or reference is scored.
    for row in records:
        task = next(t for t in tasks if t['name'] == row['case'])
        row.update(reference=task['description'], outputs=task['outputs'], parameters=task['parameter_names'],
                   student=students[task['description'], 'hybrid'])
        judge = evaluator(without_answers(task))
        errors = []
        exact = 0
        for item in row['groups']:
            serial = item['graph']
            graph = executable_graph(tuple(map(tuple, serial['nodes'])), tuple(serial['roots']))
            result = assess(graph, task)
            quality, _ = judge.quality(graph)
            count = len(item['draws'])
            item.update(count=count, validation_mse=quality[1] if quality is not None else None, **result)
            if 'test_mse' in result:
                errors.extend([result['test_mse']]*count)
            exact += count*(result['distance'] == 0.)
        row.update(valid=len(errors), exact=exact, median_valid_test_mse=float(np.median(errors)) if errors else None)
        assert sorted(d for g in row['groups'] for d in g['draws']) == list(range(1,N_SAMPLES+1))


def main():
    from .terminal_gallery import render
    torch.set_num_threads(1)
    _, tasks = cases()
    folder = RESULTS/'terminal_reward'
    records = []
    for mode in MODES:
        policy = FlowPolicy()
        policy.load_state_dict(torch.load(folder/mode/'model.pt', weights_only=True))
        policy.eval()
        for i, task in enumerate(tasks):
            seed = 10000 + SEED + i
            groups = sample(policy, without_answers(task), seed)
            records.append(dict(mode=mode, case=task['name'], title=task['title'].split(' · ')[-1],
                                seed=seed, n=N_SAMPLES, temperature=1., groups=groups))

    assess_samples(records, tasks)
    (folder/'samples.json').write_text(json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    render(records, folder)


if __name__ == '__main__':
    main()
