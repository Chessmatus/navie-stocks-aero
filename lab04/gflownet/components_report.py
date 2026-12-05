"""Freeze ten stochastic draws per model, then fit and score each support."""
import csv
import json
from statistics import median
from itertools import groupby

import numpy as np
import torch

from .compare import assess
from .components import ComponentGraph, ComponentPolicy, DEST, NAMES, features, tasks
from .j_complexity import WEIGHTS
from .per_equation import schema_for
from .per_equation_report import sample_individual
from .protocol import SEED, cases
from .terminal_gallery import render
from data.synthetic import HOLDOUT_FORMULAS


def main():
    torch.set_num_threads(1)
    examples = tasks()
    originals = {t['name']: t for t in cases()[1]}
    truth = {name: weights for name, _, _, weights, _ in HOLDOUT_FORMULAS}
    rows, flat = [], []
    for weight in WEIGHTS:
        for i, task in enumerate(examples):
            model = ComponentPolicy().eval()
            model.load_state_dict(torch.load(DEST/str(weight)/'j'/task['name']/'model.pt', weights_only=True))
            seed = 10000 + SEED + i
            groups, traces = sample_individual(model, schema_for(task), seed)
            row = dict(mode=str(weight), case=task['name'], seed=seed, reference=task['description'],
                       n=10, outputs=task['outputs'], parameters=task['parameter_names'],
                       component_names=NAMES, groups=groups, stop_traces=traces)
            original = originals[task['name']]
            table, observed = task['splits']['test']
            offset, design, ids = original['reference'].design(table)
            clean = offset + design @ np.take(truth[task['name'].removeprefix('synthetic_holdout_')],ids)
            basis = features(table)
            row['reference_fit'] = assess(task['reference'], task)
            row['original_reference_fit'] = assess(original['reference'], original)
            row['noise_mse'] = float(np.mean((observed - clean)**2))
            row['exact'] = row['valid'] = 0
            for item in groups:
                serial = item['graph']
                graph = ComponentGraph(tuple(map(tuple,serial['nodes'])),tuple(serial['roots']))
                result = assess(graph, task)
                count = len(item['draws'])
                item.update(result, count=count, terms=graph.terms)
                if 'test_mse' in result:
                    fitted = [result['weights'][task['parameter_names'][j]] for j in graph.terms]
                    predicted = (basis[:,graph.terms] @ fitted)[:,None]
                    np.testing.assert_allclose(np.mean((predicted-observed)**2), result['test_mse'])
                    item['clean_mse'] = float(np.mean((predicted-clean)**2))
                    item['fitted_formula'] = graph.formulas(task['outputs'], dict(zip(graph.terms, fitted)))[0]
                    row['valid'] += count
                row['exact'] += count * (graph.terms == task['reference'].terms)
                assert (graph.terms == task['reference'].terms) == (result['distance'] == 0)
                for draw in item['draws']:
                    flat.append(dict(weight=weight,case=task['name'],draw=draw,terms=len(graph.terms),
                                     support=','.join(str(j+1) for j in graph.terms),
                                     fitted_formula=item.get('fitted_formula'),test_mse=result.get('test_mse'),
                                     clean_mse=item.get('clean_mse'),exact=result['distance']==0,
                                     reference_test_mse=row['reference_fit']['test_mse']))
            assert sorted(d for g in groups for d in g['draws']) == list(range(1,11))
            rows.append(row)
    (DEST/'samples.json').write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False)+'\n')
    with (DEST/'draws.csv').open('w', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=flat[0])
        writer.writeheader()
        writer.writerows(sorted(flat,key=lambda r:(r['weight'],r['case'],r['draw'])))
    render(rows, DEST, labels={str(w):f'J, λ = {w}' for w in WEIGHTS})
    report = ['# Взвешенная сумма компонент', '',
              'Общий словарь в порядке индексов от 1 до 9: ' + ', '.join(NAMES) + '. '
              'Для всех задач доступны все девять компонент. Коэффициенты независимы. '
              'SCALE выбирает свободную компоненту и её скаляр, ADD складывает два свободных результата, '
              'STOP завершает граф при одном выходе. Максимум — девять ветвей и восемь сложений. '
              'Порядок сложения учитывается в графе генерации, при проверке набора компонент суммы приводятся к общему порядку.',
              '', 'Все 18 GNN обучены с нуля по trajectory balance, по 1000 обновлений с четырьмя генерациями. '
              'Обратная политика равномерно выбирает удаляемую вершину. Полный J включает нормированную '
              'валидационную MSE, стоимость рёбер, KL и расстояние до эталонной структуры в этом словаре. '
              'Содержимое эталона влияет на награду. Коэффициенты оцениваются по 192 строкам train, '
              'тестовая MSE — по 128 отложенным строкам.', '',
              '| Вес ребра | Вычислимые прогнозы | Ровно нужные компоненты | Медиана числа компонент |',
              '|---:|---:|---:|---:|']
    for w in WEIGHTS:
        subset=[r for r in flat if r['weight']==w]
        report.append(f"| {w} | {sum(r['test_mse'] is not None for r in subset)}/60 | "
                      f"{sum(r['exact'] for r in subset)}/60 | {median(r['terms'] for r in subset):g} |")
    report.extend(['', 'У одного набора из k компонент бывает несколько графов суммы. '
                   'При коммутативном бинарном ADD и различных компонентах число деревьев равно (2k−3)!! для k ≥ 2. '
                   'Для четырёх компонент это 15 деревьев, для девяти — 2 027 025. '
                   'В реализации GFlowNet отдельным терминальным состоянием служит каждое дерево. '
                   'Поэтому общий вес набора компонент зависит и от числа деревьев, даже когда награда конкретных деревьев совпадает.'])
    example=next(r for r in rows if r['mode']=='0.002' and r['case'].endswith('square_difference_log'))
    report.extend(['','## Квадрат разности и логарифм','',
                   'Истинный отклик: $1.3x^2-2.6xy+1.3y^2-0.75\\log(1+y)$. '
                   'После МНК на четырёх независимых коэффициентах правильный набор компонент дал '
                   f"тестовую MSE {example['reference_fit']['test_mse']:.8g}. Исходная формула с двумя "
                   f"коэффициентами дала {example['original_reference_fit']['test_mse']:.8g}.",
                   '', '| Генерация | Подогнанная формула | MSE test к наблюдениям | MSE test к чистой функции |',
                   '|---:|---|---:|---:|'])
    sample=[r for r in flat if r['weight']==.002 and r['case']==example['case']]
    for _, group in groupby(sorted(sample, key=lambda r:r['support']), key=lambda r:r['support']):
        members=list(group)
        r=members[0]
        draws=', '.join(str(d) for d in sorted(m['draw'] for m in members))
        report.append(f"| {draws} | {r['fitted_formula']} | {r['test_mse']:.6g} | {r['clean_mse']:.6g} |")
    report.extend(['','При занулении y единственная компонента xy обращается в ноль. Полный J в такой задаче '
                   'назначает эталону xy минимальную награду из-за неопределимой KL, хотя обычная МНК и тестовый прогноз вычислимы.',
                   '', '[Графы с частотами](gallery.html) · [Все 180 генераций и MSE](draws.csv)',
                   '', 'Для повторения запустите модуль `lab04.gflownet.components` для каждой пары веса '
                   'и индекса задачи (0–5), затем `python -m lab04.gflownet.components_report`.'])
    (DEST/'report.md').write_text('\n'.join(report)+'\n')


if __name__=='__main__':
    main()
