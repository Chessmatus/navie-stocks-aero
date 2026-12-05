"""Frequency-weighted final-sample histograms in the original response units."""
import json

import matplotlib.pyplot as plt
import numpy as np

from .run import DEST

SPLITS = ('validation', 'test')


def samples(record):
    path = (DEST / record['result']).with_name('post_scores.json')
    rows = json.loads(path.read_text())
    counts = np.array([row['n'] for row in rows], dtype=int)
    assert counts.sum() == 1024 and np.all(counts > 0)
    draws = {split: np.repeat([np.nan if row[split+'_mse'] is None else row[split+'_mse']
                               for row in rows], counts) for split in SPLITS}
    assert np.nanmin(draws['validation']) == record['winner']['validation_mse']
    return draws


def common_boundaries(pair):
    # Give each reward/split a place in the shared scale; only finite errors define the bins.
    values = np.concatenate([a[np.isfinite(a)] for draws in pair for a in draws.values()])
    return np.unique([float(f'{q:.1g}') for q in np.quantile(values, [.1, .5, .8, .95])])


def distribution_figure(draws, boundaries, path):
    edges = np.r_[-np.inf, boundaries, np.inf]
    def fmt(v):
        return f'{v:.6g}'.replace('e-0','e-').replace('e+0','e+')
    labels = [f'< {fmt(boundaries[0])}']
    labels += [f'{fmt(a)} – {fmt(b)}' for a,b in zip(boundaries,boundaries[1:])]
    labels += [f'≥ {fmt(boundaries[-1])}', 'Нет MSE']
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(3.15,2.1))
    fig.subplots_adjust(left=.36,right=.93,top=.80,bottom=.22)
    medians = {}
    for split, offset, color in [('validation',-.19,'#225786'), ('test',.19,'#b84b34')]:
        scores = draws[split]
        finite = scores[np.isfinite(scores)]
        hist = np.r_[np.histogram(finite,bins=edges)[0], len(scores)-len(finite)]
        assert hist.sum() == len(scores) == 1024
        medians[split] = float(np.median(finite))
        ax.barh(y+offset, 100*hist/len(scores), height=.34, color=color, label=split, zorder=3)
    ax.set_yticks(y,labels)
    ax.set_ylim(len(y)-.52,-.52)
    ax.set_xlim(0,100)
    ax.set_xticks([0,25,50,75,100])
    ax.set_xlabel('Доля из 1024 генераций, %', fontsize=9,labelpad=2)
    ax.tick_params(axis='both',labelsize=8.6,length=0,pad=2)
    ax.grid(axis='x',color='#dadada',lw=.5,zorder=0)
    ax.spines[['top','right','left']].set_visible(False)
    ax.legend(loc='lower center',bbox_to_anchor=(.42,1.01),frameon=False,ncol=2,
              fontsize=9,handlelength=1.05,handletextpad=.32,columnspacing=.65)
    fig.savefig(path)
    plt.close(fig)
    return medians
