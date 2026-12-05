"""Compare the paired GNN size-penalty runs with the unpenalized checkpoints."""
import csv
import json
from statistics import mean

from .gnn import run_folder
from .per_equation import MODES
from .protocol import CFG, RESULTS

FACTORS = (1., .5, .1)
ROOT = RESULTS/'gnn_size_penalty'


def analyze():
    summaries, sizes, errors = [], {}, {}
    for factor in FACTORS:
        rows = json.loads((run_folder(factor)/'samples.json').read_text())
        for mode in MODES:
            cases = [r for r in rows if r['mode']==mode]
            lengths = [len(g['graph']['nodes']) for r in cases for g in r['groups'] for _ in g['draws']]
            stop = [s['p_stop'] for r in cases for t in r['stop_traces'] for s in t
                    if s['allowed'] and s['options']>1]
            assert len(cases)==6 and len(lengths)==60
            assert all(sorted(d for g in r['groups'] for d in g['draws']) == list(range(1,11)) for r in cases)
            sizes[mode,factor] = lengths
            summaries.append(dict(mode=mode,factor=factor,mean_nodes=mean(lengths),at_limit=lengths.count(CFG.max_ops),
                                  optional_p_stop=mean(stop),valid=sum(r['valid'] for r in cases),
                                  exact=sum(r['exact'] for r in cases)))
            for r in cases:
                errors[r['reference'],mode,factor] = r['median_valid_test_mse'],r['valid']
    return summaries,sizes,errors


def plot(sizes):
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes = plt.subplots(1,2,figsize=(9,3.6),sharey=True,layout='constrained')
    bins = [(1,1),(2,5),(6,10),(11,21),(22,22)]
    x = np.arange(len(bins))
    for ax,mode in zip(axes,MODES):
        for j,(q,color) in enumerate(zip(FACTORS,('#95a1ac','#197878','#d17138'))):
            lengths = sizes[mode,q]
            counts = [sum(lo<=n<=hi for n in lengths) for lo,hi in bins]
            ax.bar(x+(j-1)*.25,counts,width=.24,color=color,label=f'q = {q:g}')
        ax.set_title('Награда по '+mode.upper())
        ax.set_xticks(x,['1','2–5','6–10','11–21','22'])
        ax.set_xlabel('Число операций')
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylim(0,65)
    axes[0].set_ylabel('Генераций из 60')
    axes[0].legend(frameon=False,fontsize=9)
    fig.savefig(ROOT/'lengths.png',dpi=150)
    plt.close(fig)


def main():
    summaries,sizes,errors = analyze()
    with (ROOT/'comparison.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    table = ['| Награда | q | Средняя длина | Длина 22 | P(STOP) при доступном продолжении | Вычислимы | Точные графы |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        table.append(f"| {r['mode'].upper()} | {r['factor']:g} | {r['mean_nodes']:.2f} | {r['at_limit']}/60 | "
                     f"{100*r['optional_p_stop']:.3f}% | {r['valid']}/60 | {r['exact']}/60 |")
    detail = ['| Уравнение | RMSE, q=1 | RMSE, q=0.5 | RMSE, q=0.1 | J, q=1 | J, q=0.5 | J, q=0.1 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for ref in dict.fromkeys(ref for ref,_,_ in errors):
        cells = []
        for mode in MODES:
            for q in FACTORS:
                mse,n = errors[ref,mode,q]
                value = f'{mse:.4g}' if mse is not None else '—'
                cells.append(f'{value} ({n}/10)')
        detail.append('| `'+ref+'` | '+' | '.join(cells)+' |')
    report = ('# Влияние штрафа за размер DAG\n\n'+'\n'.join(table)+
              '\n\n![Распределение длины графов](lengths.png)\n\n'
              'Медианная тестовая MSE по вычислимым генерациям с учётом повторов. '
              'В скобках указано, сколько графов из десяти дали вычислимый прогноз.\n\n'+'\n'.join(detail)+'\n')
    (ROOT/'comparison.md').write_text(report)
    plot(sizes)
    print(report)


if __name__ == '__main__':
    main()
