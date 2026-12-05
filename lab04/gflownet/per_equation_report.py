"""Evaluate individual checkpoints with precisely the conditional run's sampling protocol."""
from dataclasses import asdict
import csv
import json
from statistics import mean

import torch

from .per_equation import DEST, MODES, IndividualPolicy, schema_for
from .protocol import CFG, RESULTS, SEED, cases
from .terminal_gallery import render
from .terminal_report import N_SAMPLES, assess_samples, structure_key


@torch.no_grad()
def sample_individual(policy, schema, seed):
    torch.manual_seed(seed)
    groups, traces = {}, []
    for draw in range(1, N_SAMPLES+1):
        trace = []
        graph, _, _, _ = policy.sample(schema, stop_trace=trace)
        item = groups.setdefault(structure_key(graph),dict(graph=asdict(graph),draws=[]))
        item['draws'].append(draw)
        traces.append(trace)
    return sorted(groups.values(),key=lambda g:(-len(g['draws']),g['draws'][0])), traces


def main(policy_type=IndividualPolicy, destination=DEST, reference_dir=RESULTS/'terminal_reward',
         reference_metric='conditional_median_test_mse'):
    torch.set_num_threads(1)
    _, tasks = cases()
    rows = []
    for mode in (*MODES,'initial'):
        for i, task in enumerate(tasks):
            torch.manual_seed(SEED)
            model = policy_type().eval()
            if mode!='initial':
                model.load_state_dict(torch.load(destination/mode/task['name']/'model.pt',weights_only=True))
            seed = 10000+SEED+i
            groups,traces = sample_individual(model,schema_for(task),seed)
            rows.append(dict(mode=mode,case=task['name'],seed=seed,temperature=1.,n=N_SAMPLES,
                             groups=groups,stop_traces=traces))
    assess_samples(rows,tasks)
    (destination/'samples.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    previous_rows = {(r['mode'],r['case']):r for r in json.loads((reference_dir/'samples.json').read_text())}
    summary = []
    for row in rows:
        traces = row['stop_traces']
        legal = [s['p_stop'] for t in traces for s in t if s['allowed'] and s['options']>1]
        previous = previous_rows.get((row['mode'],row['case']),{})
        summary.append(dict(reference=row['reference'],mode=row['mode'],case=row['case'],
                            distinct=len(row['groups']),valid=row['valid'],exact=row['exact'],
                            at_limit=sum(len(t)-1==CFG.max_ops for t in traces),
                            mean_nodes=mean(len(t)-1 for t in traces),optional_stops=len(legal),
                            mean_p_when_optional=mean(legal) if legal else None,
                            median_test_mse=row['median_valid_test_mse'],
                            **{reference_metric:previous.get('median_valid_test_mse')}))
    with (destination/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    render([r for r in rows if r['mode'] in MODES],destination)


if __name__=='__main__':
    main()
