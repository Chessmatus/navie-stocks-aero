"""Compare the ten baseline-weight draws with fitted and known-coefficient references."""
import json

import numpy as np

from .j_complexity import ROOT
from .log1p import executable_graph
from .protocol import CFG, cases
from data.synthetic import HOLDOUT_FORMULAS
from lab4_core.losses.rl.graph_loss import fit_graph, predict
from lab4_core.network.graph import INPUTS, NODE_START, WEIGHT_START

DEST = ROOT/'log1p'
EXAMPLE = 'square_difference_log'


def fitted_errors(graph, task, clean):
    splits = task['splits']
    fit, reason = fit_graph(graph, *splits['train'], require_identifiable=True)
    if reason:
        return {'reason': 'train · ' + reason}
    result = {'weights': {task['parameter_names'][i]: float(w) for i, w in zip(fit.ids, fit.weights)}}
    for split in ('train', 'test'):
        x, y = splits[split]
        prediction, reason = predict(graph, x, fit)
        if reason:
            result['reason'] = split + ' · ' + reason
            return result
        result[split] = float(np.mean((prediction-y)**2))
    result['clean'] = float(np.mean((prediction-clean)**2))
    return result


def equations(graph, parameter_names):
    names = dict(enumerate(INPUTS))
    names.update({WEIGHT_START+i: name for i, name in enumerate(parameter_names)})
    lines = []
    binary = {'ADD': '+', 'SUB': '−', 'MUL': '×', 'SCALE': '×', 'DIV': '/'}
    unary = {'ID': '{}', 'NEG': '−{}', 'SIN': 'sin({})', 'LOG': 'log({})',
             'LOG1P': 'log(1 + {})', 'SQUARE': '{}²'}
    for i, (op, a, b) in enumerate(graph.nodes, 1):
        left = names[a]
        rhs = f'{left} {binary[op]} {names[b]}' if op in binary else unary[op].format(left)
        names[NODE_START+i-1] = f't{i}'
        lines.append(f't{i} = {rhs}')
    lines.append(f'f = {names[graph.roots[0]]}')
    return '\n'.join(lines)


def fmt(value):
    return '—' if value is None else f'{value:.6g}'


def main():
    task = next(t for t in cases()[1] if t['name'] == 'synthetic_holdout_' + EXAMPLE)
    row = next(r for r in json.loads((DEST/'samples.json').read_text())
               if r['case']==task['name'] and r['edge_weight']==CFG.lambda_edges)
    reference = task['reference']
    true_weights = next(weights for key, _, _, weights, _ in HOLDOUT_FORMULAS if key == EXAMPLE)
    xt, yt = task['splits']['test']
    offset, design, ids = reference.design(xt)
    clean = offset + design @ np.take(true_weights, ids)
    noise_mse = float(np.mean((clean-yt)**2))
    baseline = fitted_errors(reference, task, clean)
    coef = baseline['weights']
    intro = f"""# Десять формул GFlowNet для логарифмического бенчмарка

Целевая функция $f_*(x,y)=1.3(x-y)^2-0.75\\log(1+y)$. Наблюдения содержат добавленный гауссов шум. Взята исходная стоимость ребра $\\lambda={row['edge_weight']}$, seed выборки {row['seed']}, температура 1. В таблице все десять генераций в порядке получения. Полный критерий обучения использует расстояние до эталонного графа.

Коэффициенты каждого графа оценены по 192 обучающим наблюдениям. Если в графе нет коэффициентов, его прогноз задаётся самой структурой. Тестовые оценки используют одни и те же 128 точек. Столбец «к наблюдениям» учитывает шум, столбец «к точной функции» измеряет отклонение от известного синтетического закона в тех же точках.

Эталонная структура после МНК дала $\\hat a={coef['a']:.9f}$ и $\\hat b={coef['b']:.9f}$. С исходными коэффициентами её тестовая MSE к наблюдениям равна {fmt(noise_mse)}. Это фактическая средняя квадратичная величина шума в тестовой выборке.

| Формула | MSE train к наблюдениям | MSE test к наблюдениям | MSE test к точной функции | Отношение тестовой MSE к эталону после МНК |
|---|---:|---:|---:|---:|
| Эталон после МНК | {fmt(baseline['train'])} | {fmt(baseline['test'])} | {fmt(baseline['clean'])} | 1 |"""
    table, details = [], []
    draws = sorted((d, g) for g in row['groups'] for d in g['draws'])
    for draw, group in draws:
        serial = group['graph']
        graph = executable_graph(tuple(map(tuple,serial['nodes'])),tuple(serial['roots']))
        result = fitted_errors(graph, task, clean)
        test = result.get('test')
        assert (test is None) == ('test_mse' not in group)
        if test is not None:
            np.testing.assert_allclose(test, group['test_mse'], rtol=1e-12, atol=0.)
        reason = result.get('reason')
        label = f'[№ {draw}](#генерация-{draw})'
        if reason:
            label += f' · {reason}'
        ratio = test/baseline['test'] if test is not None else None
        table.append(f"| {label} | {fmt(result.get('train'))} | {fmt(test)} | {fmt(result.get('clean'))} | {fmt(ratio)} |")
        weights = result.get('weights')
        if weights is None:
            fit = 'МНК прерван.'
        elif weights:
            fit = 'Оценки МНК: ' + ', '.join(f'{name} = {v:.10g}' for name,v in weights.items()) + '.'
        else:
            fit = 'В графе нет подбираемых коэффициентов.'
        details.append(f"### Генерация {draw}\n\n{fit} " +
                       (reason if reason else f'MSE test = {fmt(test)}.') +
                       f"\n\n~~~text\n{equations(graph, task['parameter_names'])}\n~~~")
    (DEST/'example.md').write_text('\n'.join([intro,*table])+'\n\n## Полные формулы\n\n' +
        'Каждый блок задаёт одну формулу через промежуточные выражения. Порядок совпадает с генерацией узлов.\n\n' +
        '\n\n'.join(details)+'\n')


if __name__=='__main__':
    main()
