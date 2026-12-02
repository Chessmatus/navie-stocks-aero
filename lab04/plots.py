"""Plots used both by the notebook and the slides."""
import numpy as np
import matplotlib.pyplot as plt
from .collection import LATEX
from .run import RESULTS

BLUE, RED = '#255982', '#a43e2d'


def graph_sequence(example):
    fig, axes = plt.subplots(1,4,figsize=(10,5), layout='constrained')
    for ax,k,title in zip(axes, (0,2,3,9), ('Старт','Шаг 2 из 8','Шаг 3 из 8','Итог с проверкой')):
        mask = example['path_masks'][k]
        indices = np.flatnonzero(mask)
        ys = np.linspace(.92,.08,len(indices))
        for y,j in zip(ys,indices):
            ax.annotate('',xy=(.78,.5),xytext=(.34,y),xycoords='axes fraction',
                        arrowprops=dict(arrowstyle='->',color='#70859a',lw=.8))
            ax.text(.30,y,'$'+LATEX[j]+'$',fontsize=10,ha='right',va='center',transform=ax.transAxes)
        ax.text(.86,.5,'$q_t$',fontsize=13,ha='center',va='center',transform=ax.transAxes,
                bbox=dict(boxstyle='circle,pad=.25',fc='#deebef',ec=BLUE))
        ax.set_title(title+'\n'+str(len(indices))+' ветв.',fontsize=12)
        ax.axis('off')
    return fig


def approximation(example):
    fig, ax = plt.subplots(1,2,figsize=(9,3.55),layout='constrained')
    i = np.arange(32)
    ax[0].plot(i,example['prediction'][:32],color=BLUE,label='Выбранный граф')
    ax[0].scatter(i,example['y'][:32],color=RED,s=13,label='Наблюдения')
    ax[0].set(xlabel='Точка контрольного профиля',ylabel='Скорость изменения тока',title='Локальный отклик')
    ax[1].plot(example['t'],example['trajectory'],color=BLUE,lw=3,label='Эталон')
    ax[1].plot(example['t'],example['trajectory_fit'],'--',lw=1.6,color=RED,label='Выбранный граф')
    ax[1].set(xlabel='Время, безразм.',ylabel='Ток, безразм.',title='Новое напряжение на входе')
    for a in ax:
        a.spines[['top','right']].set_visible(False)
        a.legend(frameon=False,fontsize=9)
    return fig


def frequency(example):
    fig, ax = plt.subplots(figsize=(6,3),layout='constrained')
    for key,label,style in [('response','Эталон','-'),('response_fit','Выбранный граф','--')]:
        ax.semilogx(example['omega'],abs(example[key]),style,label=label)
    ax.set(xlabel='Угловая частота, безразм.', ylabel='Модуль ток / напряжение')
    ax.legend(frameon=False)
    return fig


def performance(report):
    fig,axes = plt.subplots(1,2,figsize=(8,3),layout='constrained')
    labels = ['Порог МНК','Neural ODE','ODE + ЛР 2']
    stats = list(report['summary'].values())
    colors = ['#7c858a', BLUE, RED]
    for ax,values,heading in [(axes[0],[s['correct'] for s in stats],'Точно восстановленные графы из 45'),
                               (axes[1],[100*s['median_error'] for s in stats],'Медианная ошибка отклика, %')]:
        bars=ax.barh(labels,values,color=colors)
        ax.bar_label(bars,fmt='%g',padding=3,fontsize=9)
        ax.set_xlim(0,max(values)*1.3)
        ax.invert_yaxis()
        ax.set_title(heading,fontsize=10)
        ax.spines[['top','right','bottom']].set_visible(False)
        ax.set_xticks([])
    return fig
