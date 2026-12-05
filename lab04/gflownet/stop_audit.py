"""Reproduce the gallery draws and audit the operation policy at every decision."""
import csv
from dataclasses import asdict
import json

import numpy as np
import torch

from .compare import without_answers
from .hybrid import teacher_graph
from .policy import FlowPolicy
from .protocol import CFG, RESULTS, SEED, cases
from data.loader import contexts


@torch.no_grad()
def collect():
    folder = RESULTS/'terminal_reward'
    gallery = json.loads((folder/'samples.json').read_text())
    tasks = {t['name']:t for t in cases()[1]}
    torch.manual_seed(SEED)
    initial = FlowPolicy().eval()
    rows, references = [], []
    for mode in ('rmse', 'j'):
        model = FlowPolicy().eval()
        model.load_state_dict(torch.load(folder/mode/'model.pt', weights_only=True))
        for record in (r for r in gallery if r['mode'] == mode):
            task = tasks[record['case']]
            public = without_answers(task)
            tables = torch.from_numpy(contexts([public], CFG.context_rows))
            ctx = model.encoder(tables)[0]
            init_ctx = initial.encoder(tables)[0]
            saved = {d:g['graph'] for g in record['groups'] for d in g['draws']}
            assert len(saved) == record['n'] == 10
            torch.manual_seed(record['seed'])
            for draw in range(1, record['n']+1):
                trace = []
                graph, *_ = model.draw(ctx, public, sampling_temperature=record['temperature'], stop_trace=trace)
                assert json.loads(json.dumps(asdict(graph))) == saved[draw]
                init_trace = []
                initial.draw(init_ctx, public, replay=graph, stop_trace=init_trace)
                for t, i in zip(trace, init_trace, strict=True):
                    assert (t['step'], t['action'], t['options']) == (i['step'], i['action'], i['options'])
                    rows.append(dict(mode=mode, task=task['name'], draw=draw, **t, initial_p=i['p_stop']))
            # Counterfactual: end at the held-out reference. Used for diagnosis after inference.
            target, _ = teacher_graph(task)
            trace = []
            model.draw(ctx, public, replay=target, stop_trace=trace)
            references.append(dict(mode=mode, task=task['name'], reference=task['description'], **trace[-1]))
    return rows, references


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    summary = []
    for mode in ('rmse','j'):
        for step in sorted({r['step'] for r in rows if r['mode']==mode}):
            batch = [r for r in rows if r['mode']==mode and r['step']==step]
            legal = [r for r in batch if r['allowed']]
            summary.append(dict(mode=mode, step=step, n=len(batch), allowed=len(legal),
                                forced=sum(r['options']==1 and r['allowed'] for r in batch),
                                selected=sum(r['action']=='STOP' for r in batch),
                                mean_p=float(np.mean([r['p_stop'] for r in batch])),
                                allowed_p=float(np.mean([r['p_stop'] for r in legal])) if legal else None,
                                max_p=max(r['p_stop'] for r in batch),
                                initial_allowed_p=float(np.mean([r['initial_p'] for r in legal])) if legal else None))
    return summary


def plot(summary, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, (a,b) = plt.subplots(2, 1, figsize=(9,6.4), sharex=True, layout='constrained')
    for mode, color, mark in [('rmse','#006f69','o'), ('j','#ad4e18','s')]:
        s = [v for v in summary if v['mode']==mode]
        x = [v['step'] for v in s]
        label = 'Награда по '+mode.upper()
        a.plot(x, [v['allowed']/v['n'] for v in s], marker=mark, ms=4, color=color, label=label)
        b.plot(x, [v['allowed_p'] if v['allowed_p'] is not None else np.nan for v in s],
               marker=mark, ms=4, color=color, label=label)
    b.text(13.5, .008, 'STOP запрещён на всех\nнаблюдавшихся траекториях', ha='center', color='#546269')
    b.annotate('Вынужденная остановка', (22,1), xytext=(-8,-16), textcoords='offset points',
               ha='right', va='top', fontsize=9)
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    a.set_title('В какой доле состояний можно остановиться?', loc='left')
    a.set_ylabel('Доля из 60 траекторий')
    b.set_title('Какова средняя вероятность STOP, когда он разрешён?', loc='left')
    b.set_yscale('log')
    b.set_ylabel('Вероятность · лог. шкала')
    b.set_xlabel('Уже добавлено операций')
    b.set_xticks(range(0,CFG.max_ops+1,2))
    for ax in (a,b):
        ax.axvline(CFG.max_ops, color='#667777', ls=':', lw=1)
        ax.grid(axis='y', alpha=.23)
        ax.spines[['top','right']].set_visible(False)
    a.legend(frameon=False)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    folder = RESULTS/'terminal_reward'/'stop'
    folder.mkdir(exist_ok=True)
    rows, references = collect()
    summary = summarize(rows)
    write_csv(folder/'decisions.csv', rows)
    write_csv(folder/'by_step.csv', summary)
    write_csv(folder/'reference_stops.csv', references)
    plot(summary, folder/'stop.png')


if __name__ == '__main__':
    main()
