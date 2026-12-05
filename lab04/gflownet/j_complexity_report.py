"""Sample the retrained policies and compare their edge counts across three edge weights without literal operands."""
import argparse
import csv
import json
from statistics import mean, median

import torch

from .gnn import GraphPolicy, PreLog1pGraphPolicy
from .j_complexity import ROOT, WEIGHTS
from .per_equation import schema_for
from .per_equation_report import sample_individual
from .protocol import CFG, SEED, cases
from .terminal_gallery import render
from .terminal_report import N_SAMPLES, assess_samples
from lab4_core.network.graph import Graph, INPUTS, NODE_START, WEIGHT_START


def statistics(rows):
    edges, operations, errors = [], [], []
    for row in rows:
        for group in row['groups']:
            count = group['count']
            edges.extend([group['edges']] * count)
            operations.extend([len(group['graph']['nodes'])] * count)
            if 'test_mse' in group:
                errors.extend([group['test_mse']] * count)
    optional = [step['p_stop'] for row in rows for trace in row['stop_traces'] for step in trace
                if step['allowed'] and step['options'] > 1]
    return dict(optional_states=len(optional), mean_optional_stop=mean(optional) if optional else None,
                draws=len(edges), mean_edges=mean(edges), median_edges=median(edges),
                mean_operations=mean(operations), at_limit=operations.count(CFG.max_ops),
                valid=len(errors), exact=sum(row['exact'] for row in rows),
                median_test_mse=median(errors) if errors else None)


def save_table(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main(without_log1p=False):
    destination = ROOT if without_log1p else ROOT/'log1p'
    torch.set_num_threads(1)
    _, tasks = cases()
    rows = []
    for weight in WEIGHTS:
        for i, task in enumerate(tasks):
            policy = (PreLog1pGraphPolicy() if without_log1p else GraphPolicy()).eval()
            path = destination/str(weight)/'j'/task['name']/'model.pt'
            policy.load_state_dict(torch.load(path, weights_only=True))
            seed = 10000 + SEED + i
            groups, traces = sample_individual(policy, schema_for(task), seed)
            available = {INPUTS.index(name) for name in task['inputs']}
            available.update(range(WEIGHT_START, WEIGHT_START + len(task['parameter_names'])))
            for group in groups:
                for step, (_, a, b) in enumerate(group['graph']['nodes']):
                    assert all(k in available or NODE_START <= k < NODE_START + step
                               for k in (a, b) if k >= 0)
            ref_has_literal = any(len(INPUTS) <= k < WEIGHT_START for k in task['reference'].live())
            rows.append(dict(mode='j', edge_weight=weight, case=task['name'], seed=seed,
                            allow_literals=False, reference_uses_literal=ref_has_literal,
                            temperature=1., n=N_SAMPLES, groups=groups, stop_traces=traces))
    assess_samples(rows, tasks)
    for row in rows:
        for group in row['groups']:
            serial = group['graph']
            graph = Graph(tuple(map(tuple, serial['nodes'])), tuple(serial['roots']))
            adjacency, _ = graph.matrix(row['outputs'])
            group['edges'] = int(adjacency.sum())
    (destination/'samples.json').write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False)+'\n')
    save_table(destination/'by_case.csv', [dict(weight=r['edge_weight'], formula=r['reference'],
                                    **statistics([r])) for r in rows])
    save_table(destination/'comparison.csv', [dict(weight=w, **statistics([r for r in rows if r['edge_weight']==w]))
                                  for w in WEIGHTS])
    render([dict(r, mode=str(r['edge_weight'])) for r in rows], destination,
           labels={str(w): f'J, λ = {w}' for w in WEIGHTS})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--without-log1p', action='store_true')
    main(parser.parse_args().without_log1p)
