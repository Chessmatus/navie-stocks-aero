"""Freeze independent per-equation samples before unblinding references and test rows."""
from dataclasses import asdict
import csv
import json
from statistics import median

import torch

from .compare import assess
from .per_equation_slots import DEST, ExpressionPolicy
from .protocol import RESULTS, SEED, cases
from .terminal_gallery import render
from .terminal_report import N_SAMPLES, structure_key


@torch.no_grad()
def sample(policy, seed):
    torch.manual_seed(seed)
    groups, traces = {}, []
    for draw in range(1,N_SAMPLES+1):
        graph, _, _, _, trace = policy.draw()
        key = structure_key(graph)
        item = groups.setdefault(key,dict(graph=graph,draws=[]))
        item['draws'].append(draw)
        traces.append(trace)
    return sorted(groups.values(),key=lambda v:(-len(v['draws']),v['draws'][0])), traces


def main():
    torch.set_num_threads(1)
    _,tasks = cases()
    frozen = []
    for mode in ('rmse','j_data','initial'):
        for i,task in enumerate(tasks):
            torch.manual_seed(SEED)
            model = ExpressionPolicy().eval()
            if mode != 'initial':
                model.load_state_dict(torch.load(DEST/mode/task['name']/'model.pt',weights_only=True))
            seed = 10000+SEED+i
            groups,traces = sample(model,seed)
            frozen.append((task, mode, seed, groups, traces))

    old_rows = json.loads((RESULTS/'terminal_reward/samples.json').read_text())
    old = {(r['case'],r['mode']):r for r in old_rows}
    rows, summary = [], []
    for task,mode,seed,groups,traces in frozen:
        errors, sizes = [], []
        exact = 0
        for item in groups:
            g = item['graph']
            result = assess(g,task)
            n = len(item['draws'])
            item.update(graph=asdict(g),count=n,**result)
            if 'test_mse' in result:
                errors.extend([result['test_mse']]*n)
            sizes.extend([len(g.nodes)]*n)
            exact += n*(result['distance']==0)
        assert sorted(i for item in groups for i in item['draws']) == list(range(1,N_SAMPLES+1))
        assert all(all(0 < p < 1 for p in trace) for trace in traces)
        rows.append(dict(case=task['name'],reference=task['description'],mode=mode,seed=seed,n=N_SAMPLES,
                         groups=groups, p_stop_by_draw=traces,valid=len(errors),exact=exact,
                         outputs=task['outputs'],parameters=task['parameter_names']))
        previous = old[task['name'],'j' if mode=='j_data' else 'rmse'] if mode!='initial' else {}
        summary.append(dict(case=task['name'],reference=task['description'],mode=mode,distinct=len(groups),
                            valid=len(errors),exact=exact,zero_ops=sizes.count(0),mean_nodes=sum(sizes)/N_SAMPLES,
                            max_nodes=max(sizes),p_stop_empty=traces[0][0],
                            median_test_mse=median(errors) if errors else None,
                            previous_median_test_mse=previous.get('median_valid_test_mse')))
    (DEST/'samples.json').write_text(json.dumps(rows,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    with (DEST/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    render([r for r in rows if r['mode']!='initial'],DEST)


if __name__=='__main__':
    main()
