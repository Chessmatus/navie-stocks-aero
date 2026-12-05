"""Summarize checkpoint diagnostics without pooling independent proposal budgets."""
import json
import numpy as np

from .budget import CHECKPOINTS, DRAW_SEEDS, STUDY
from .protocol import RESULTS, cases
from lab4_core.network.graph import Graph, graph_distance


def read(path):
    return json.loads(path.read_text())


def median(numbers):
    return float(np.median(numbers))


def plot_curves(rows, diagnostics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), layout='constrained')
    steps = [r['step'] for r in diagnostics]
    for method, label, color in [('flow', 'GFlowNet', '#176875'),
                                 ('reinforce', 'REINFORCE', '#aa513c')]:
        errors = [100*r['typical'] for r in rows if r['method'] == method]
        axes[0].plot(steps, errors, '-o', color=color, label=label)
    axes[0].set(ylabel='Относительная ошибка, %', title='Шесть отложенных формул')
    for key, label, color in [('gap_last_round', 'Новые пути обучения', '#176875'),
                              ('gap_fixed', 'Те же 448 путей', '#aa513c')]:
        axes[1].plot(steps, [r[key] for r in diagnostics], '-o', color=color, label=label)
    axes[1].set(ylabel='Модуль логарифмической невязки', title='Баланс траекторий GFlowNet')
    for ax in axes:
        ax.set_xticks(steps)
        ax.set_xlabel('Шаги Adam')
        ax.legend(frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(STUDY/'learning_curve.png', dpi=165)
    plt.close(fig)


def main():
    fixed = read(STUDY/'fixed_trajectories.json')
    fresh = read(STUDY/'train_proposals.json')
    references = {case["name"]:case["reference"] for case in cases()[1]}
    rows = []
    details = []
    for step in CHECKPOINTS:
        runs = [read(STUDY/str(step)/f'draw_{seed}'/'comparison.json') for seed in DRAW_SEEDS]
        if step == 210:
            assert runs[0] == read(RESULTS/'comparison.json'), 'Original evaluation did not reproduce.'
        # Post-hoc diagnostic: was the labelled graph ever in the frozen pool?
        exact_proposals = dict(flow=0, reinforce=0)
        for seed in DRAW_SEEDS:
            for trial in read(STUDY/str(step)/f'draw_{seed}'/'selection.json'):
                for row in trial['proposals']:
                    values = row['graph']
                    graph = Graph(tuple(map(tuple,values['nodes'])),tuple(values['roots']))
                    if graph_distance(graph, references[trial['name']]) == 0:
                        exact_proposals[trial['method']] += 1
        for method in ('flow', 'reinforce'):
            per_case = {}
            for run in runs:
                for row in run:
                    if row['method'] == method:
                        per_case.setdefault(row['case'], []).append(row)
            assert len(per_case) == 6
            case_errors = []
            cases_exact = 0
            missing = 0
            primary, greedy = [], []
            for case, repeats in per_case.items():
                assert len(repeats) == len(DRAW_SEEDS)
                # An unusable prediction ranks worse than every finite error in medians.
                errors = [r['best'].get('test_rel_l2', np.inf) if r['best'] else np.inf for r in repeats]
                missing += sum(not np.isfinite(e) for e in errors)
                exact = sum(r['best'] is not None and r['best']['distance']==0 for r in repeats)
                cases_exact += exact
                case_errors.append(median(errors))
                primary.append(errors[0])
                greedy.append(repeats[0]['greedy'].get('test_rel_l2',np.inf))
                details.append(dict(step=step, method=method, case=case,
                                    median=case_errors[-1], original_draw=primary[-1],
                                    exact=exact, usable=sum(np.isfinite(errors)).item()))
            draws_medians = [median([r['best']['test_rel_l2'] if r['best'] and 'test_rel_l2' in r['best'] else np.inf
                                     for r in run if r['method']==method]) for run in runs]
            rows.append(dict(step=step, method=method,
                             typical=median(case_errors), primary=median(primary), greedy=median(greedy),
                             min_draw= min(draws_medians), max_draw=max(draws_medians),
                             exact=cases_exact, exact_proposals=exact_proposals[method], missing=missing))
    history = read(STUDY/'840'/'flow_training.json')
    diagnostic = []
    for step in CHECKPOINTS:
        valid = [r for r in fixed if r['valid']]
        live = [r for r in fresh if r['step']==step]
        diagnostic.append(dict(step=step,
            gap_last_round=median([r['median_abs_gap'] for r in history[step-14:step]]),
            gap_fixed=median([abs(r['gaps'][str(step)]) for r in fixed]),
            gap_fixed_valid=median([abs(r['gaps'][str(step)]) for r in valid]),
            training_J=median([r['J'] for r in live]),
            training_valid=sum(r['valid'] for r in live)/len(live)))
    result = dict(summary=rows, cases=details, diagnostic=diagnostic,
                  fixed_paths=len(fixed), valid_fixed_paths=len(valid), seeds=DRAW_SEEDS)
    (STUDY/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    plot_curves(rows, diagnostic)
    print(json.dumps(dict(summary=rows,diagnostic=diagnostic),indent=2))


if __name__=='__main__':
    main()
