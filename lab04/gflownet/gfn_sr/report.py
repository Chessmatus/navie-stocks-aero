"""Generate an offline tree gallery, a held-out physics plot and the experiment report."""
import base64
from html import escape
import json
import subprocess

from .run import DEST, datasets, prepare

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ..terminal_gallery import CSS, dot_program
from .fit import evaluate
from .tree import OPS, ARITY

SOURCE = 'https://arxiv.org/pdf/2312.00396'
PHYSICAL_SOURCE = 'https://doi.org/10.1126/science.1165893'


def fmt(x):
    return '—' if x is None else f'{x:.5g}'


def svg(tree):
    lines=['digraph G {', 'graph [rankdir=TB,bgcolor="transparent",ordering=out];',
           'node [shape=box,style="rounded,filled",fontname="Arial"];']
    parents=[]
    constants=iter(tree['constants'])
    for i,token in enumerate(tree['prefix']):
        label = fmt(next(constants)) if token=='C' else token
        color = '#d3ebdf' if token in OPS else '#ffe5b7' if token=='C' else '#d3e9f9'
        lines.append(f'n{i} [label={json.dumps(label)},fillcolor="{color}"];')
        if parents:
            parent,port=parents.pop()
            lines.append(f'n{parent} -> n{i} [label="{port}"];')
        arity=ARITY[OPS.index(token)] if token in OPS else 0
        parents.extend((i,k) for k in range(arity,0,-1))
    assert not parents
    result=subprocess.run([dot_program(),'-Tsvg'],input='\n'.join(lines+['}']),
                          text=True,capture_output=True,check=True).stdout
    return 'data:image/svg+xml;base64,'+base64.b64encode(result.encode()).decode()


def gallery(records):
    sections,options=[],[]
    for i,(label,r) in enumerate(records):
        options.append(f'<option value="s{i}">{escape(label)}</option>')
        cards=[]
        for heading,t in [('Наиболее частое дерево',r['mode']),('По validation из последних 1024',r['best_post']),
                          ('По validation из полного пула',r['best_validation'])]+[
                              ('Генерации '+', '.join(map(str,t['draws'])),t) for t in r['first10']]:
            cards.append(f'<article><header><b>{heading}</b></header><img style="width:100%;height:320px" '
                         f'src="{svg(t)}" alt="Дерево выражения"><footer><code>{escape(t["formula"])}</code>'
                         f'<p>MSE test {fmt(t["test_mse"])} · Частота {t["count"]}/1024</p></footer></article>')
        meta=''
        if r['stage']=='physics':
            meta=(f'<p>Q = q/{fmt(r["xscale"][0])}, V = dq/dt / {fmt(r["xscale"][1])}. '
                  f'Ускорение в единицах записи равно {fmt(r["yscale"])} × значению дерева.</p>')
        sections.append(f'<section id="s{i}" '+('hidden' if i else '')+f'><h2>{escape(label)}</h2>'
                        +meta+'<div class="grid">'+''.join(cards)+'</div></section>')
    doc='<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    doc+=f'<title>Деревья GFN-SR</title><style>{CSS}</style><main><h1>Деревья GFN-SR</h1>'
    doc+='<p>Три правила выбора и первые десять генераций. Частоты учитывают точное совпадение последовательности токенов до подстановки констант. Прочерк означает, что действительное значение MSE получить не удалось.</p>'
    doc+='<label>Задача<select id="task">'+''.join(options)+'</select></label>'+''.join(sections)
    doc+='</main><script>document.querySelector("select").onchange=e=>document.querySelectorAll("section").forEach(s=>s.hidden=s.id!==e.target.value)</script></html>'
    (DEST/'gallery.html').write_text(doc)


def report():
    lines=['# Символьная регрессия по GFN-SR','',
           'Политика отдельно учится на каждой задаче. В префиксном обходе сначала выбирается корень, затем рекурсивно левый и правый аргументы. '
           'Родитель и корень левого соседнего поддерева кодируются one-hot и поступают в двухслойную LSTM (250 скрытых координат на слой). '
           'Лист закрывает позицию. Когда все позиции заполнены, дерево завершено. Обратный переход однозначен, $P_B=1$. '
           'Словарь содержит переменные, свободный токен C, четыре арифметических операции, квадрат, корень, логарифм, экспоненту, синус и косинус. '
           'Глубина ограничена четырьмя рёбрами. Маски запрещают вложенную тригонометрию, соседние взаимно обратные операции и константу под унарной функцией или слева у бинарной операции.',
           '',r'Для каждого C подбирается своё число методом BFGS по MSE на train. Базовая награда $r=1/(1+\mathrm{RMSE}_{train})$, '
           r'адаптированная $R_B=r[1+0.9(r/B-1)]$. Минимизируется $[\log Z+\sum_t\log P_F(a_t\mid s_t)-\log R_B]^2$. '
           'Эталон и тестовые наблюдения в обучение не входят. Выражения вне вещественной области получают минимальную награду. '
           'Кэш хранит константы и ошибку каждого префикса, для выражений с C попытка повторной оптимизации проводится при каждом 32-м посещении.',
           '', 'Один seed обучения (17), 64 обновления Adam по 64 дерева на задачу, шаг 0,0005. Дополнительно сэмплированы 1024 дерева из замороженной политики. '
           'Это пилотный бюджет против примерно 25 млн оценок за запуск и 20 повторов в статье. Адаптивный порог сглаживается с коэффициентом 0,9 по очереди из 64 лучших наград. '
           'Частоты сгруппированы по префиксам. Разные алгебраические записи одной функции подсчитаны отдельно. '
           'Оценка по validation добавлена для сравнения с предыдущими опытами. Константы подогнаны только на train.',
           '',f'[Метод GFN-SR, §§ 2–3 и приложение C]({SOURCE}) · [Галерея формул, деревьев и первых десяти генераций](gallery.html)','']
    records=[]
    for stage in ('formulas','physics'):
        tasks=datasets(stage)
        lines+=['## '+('Шесть синтетических формул' if stage=='formulas' else 'Два физических уравнения по экспериментальным измерениям'),'']
        if stage=='physics':
            lines += ['Из экспериментальных записей движения взяты координата, скорость и ускорение. Производные взяты в обработке источника. '
                      'Проверяется локальное уравнение для ускорения на более позднем отрезке той же записи. Пружина: 556/140/174, маятник: 333/111/112 строк train/validation/test. '
                      'Классическая модель подогнана МНК на train. Её MSE оценивает согласие с измерениями; истинная бесшумная динамика прибора неизвестна. '
                      'Q, V и целевое ускорение обезразмерены по среднеквадратичным величинам train; угол маятника сохранён в радианах. Таблицы MSE приведены в исходных единицах отклика.',
                      '',f'[Исходные эксперименты Schmidt и Lipson]({PHYSICAL_SOURCE}) · [Подготовленные таблицы и код обработки](https://github.com/ILIAHHne63/lab4/tree/99df0241b1ead958fddc1383a8747fe9ac6e2c07/data)','']
        lines+=['Все столбцы ошибок ниже — MSE на test. «Из 1024» и «из пула» обозначают минимум по validation среди финальной выборки и среди всех встреченных деревьев соответственно. '
                'В скобках у моды указана её частота в финальной выборке.','',
                '| Задача | Мода (из 1024) | MSE моды | Из 1024 | Из пула | Эталонная структура с МНК |',
                '|---|---|---:|---:|---:|---:|']
        descriptions=[]
        for task in tasks:
            r=json.loads((DEST/stage/task['name']/'result.json').read_text())
            label=r['description'] if stage=='formulas' else ('Пружина' if 'spring' in r['task'] else 'Маятник')
            records.append((label,r))
            mode,post,best=r['mode'],r['best_post'],r['best_validation']
            lines.append(f"| {label} | {mode['formula']} ({mode['count']}) | {fmt(mode['test_mse'])} | {fmt(post['test_mse'])} | {fmt(best['test_mse'])} | {fmt(r['reference']['test_mse'])} |")
            descriptions+=['',f"**{label}**. Выбрано по validation из {r['pool_distinct']} различных деревьев: "
                           f"`{best['formula']}`. Частота этого дерева при финальном сэмплировании — {best['count']}/1024."]
            if stage=='physics':
                a,b=r['xscale']
                descriptions.append(f"В единицах записи $Q=q/{a:.8g}$, $V=\\dot q/{b:.8g}$, $\\ddot q={r['yscale']:.8g}\\,f(Q,V)$. "
                                    f"Коэффициенты классической модели: {r['reference']['weights']}.")
        lines+=descriptions+['']
    lines+=['На четырёх синтетических задачах кандидат из полного пула приблизился по MSE к эталону. '
            'Все восемь победителей по validation из полного пула встретились на обучении и отсутствовали в 1024 финальных генерациях. '
            'Мода на каждой синтетической задаче — константа или переменная. Низкая ошибка выбранного из архива дерева и восстановление формулы обученной политикой — разные показатели.',
            '', '![Проверка ускорения на отложенной части записей](physics_test.png)','',
            '## Воспроизведение','','Из корня проекта в окружении лабораторной выполните','','~~~sh',
            'for i in 0 1 2 3 4 5; do python -m lab04.gflownet.gfn_sr.run formulas "$i"; done',
            'for i in 0 1; do python -m lab04.gflownet.gfn_sr.run physics "$i"; done',
            'python -m lab04.gflownet.gfn_sr.report','~~~','']
    (DEST/'report.md').write_text('\n'.join(lines))
    gallery(records)
    fig,axes=plt.subplots(2,2,figsize=(10,5.6),layout='constrained',gridspec_kw={'width_ratios':[1.5,1]})
    for (label,r),task,(ax,resid) in zip(records[-2:],datasets('physics'),axes):
        splits,_,scale=prepare(task)
        x,y=splits['test']
        t=r['best_validation']
        pred=evaluate(t['prefix'],x,r['variables'],t['constants'])*scale
        observed=y*scale
        tab=task['splits']['test'][0]
        off,design,ids=task['reference'].design(tab)
        ref=(off+design@np.array([r['reference']['weights'][task['parameter_names'][j]] for j in ids]))[:,0]
        ax.plot(observed,color='#242930',lw=1.4,label='Наблюдения')
        ax.plot(pred,color='#216787',ls='--',lw=1.2,label='GFN-SR по validation')
        ax.plot(ref,color='#9d4a27',ls=':',lw=1.4,label='Классическая модель')
        resid.axhline(0,color='#93999e',lw=.8)
        resid.plot(pred-observed,color='#216787',lw=1)
        resid.plot(ref-observed,color='#9d4a27',lw=1,ls=':')
        ax.set_title(label+' · ускорение');resid.set_title('Остаток прогноза')
        for a in (ax,resid):
            a.set_xlabel('Номер тестового наблюдения');a.grid(alpha=.17)
        ax.legend(fontsize=8)
    fig.savefig(DEST/'physics_test.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    report()
