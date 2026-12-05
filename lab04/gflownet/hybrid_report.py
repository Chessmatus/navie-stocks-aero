"""Join saved results by formula with the executed table in the pinned student notebook."""
import hashlib
from html.parser import HTMLParser
import json

from .protocol import CFG, RESULTS, UPSTREAM, cases
from .policy import FlowPolicy
from data.loader import contexts
from lab4_core.network.graph import graph_distance
import torch

NOTEBOOK = 'notebooks/lab4_defense.ipynb'
BLOB = '841d37694245ceae7c444bb9f63458868c4187b1'


class FrameRows(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.rows.append([])
        elif tag in ('td', 'th'):
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ('td', 'th'):
            self.rows[-1].append(''.join(self.cell))
            self.cell = None


def student_results():
    raw = (UPSTREAM/NOTEBOOK).read_bytes()
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest() == BLOB
    cell = next(c for c in json.loads(raw)['cells'] if 'display(pd.DataFrame(summary))' in ''.join(c['source']))
    parser = FrameRows()
    for output in cell['outputs']:
        parser.feed(''.join(output.get('data', {}).get('text/html', [])))
    columns, *rows = parser.rows
    result = {}
    for row in rows:
        d = dict(zip(columns, row, strict=True))
        result[d['Эталон'], d['Режим']] = dict(
            test_mse=float(d['MSE test']), validation_mse=float(d['MSE validation']),
            distance=float(d['D графа']), formula=d['Прогноз'])
    assert len(result) == len(rows) == 12
    return result


@torch.no_grad()
def training_distances(directory):
    train, _ = cases()
    model = FlowPolicy()
    model.load_state_dict(torch.load(directory/'model.pt', weights_only=True))
    model.eval()
    results = []
    for task in train:
        ctx = model.encoder(torch.from_numpy(contexts([task], CFG.context_rows)))
        graph = model.draw(ctx[0], task, greedy=True)[0]
        results.append(dict(case=task['name'], distance=graph_distance(graph, task['reference'])))
    return results


def join(directory, source, controls=None):
    def local(mode):
        return {r['case']:r for r in json.loads((directory/mode/'greedy.json').read_text())}
    plain = local('hybrid')
    balance = local('hybrid_tb')
    assert len(plain) == 6 and plain.keys() == balance.keys()
    rows = []
    for name, r in plain.items():
        ref = r['reference']
        assert ref == balance[name]['reference']
        record = dict(case=name, reference=ref, student_ce=source[ref, 'ce'],
                      student_hybrid=source[ref, 'hybrid'], hybrid=r, hybrid_tb=balance[name])
        if controls is not None:
            record['pure_tb'] = controls[name]
        rows.append(record)
    return rows


def main():
    torch.set_num_threads(1)
    source = student_results()
    controls = {r['case']:r['greedy'] for r in json.loads(
        (RESULTS/'budget/840/draw_10017/comparison.json').read_text()) if r['method'] == 'flow'}
    for steps in (840, 1000):
        directory = RESULTS/'hybrid'/str(steps)
        rows = join(directory, source, controls if steps == 840 else None)
        training = {m:training_distances(directory/m) for m in ('hybrid', 'hybrid_tb')}
        for name, obj in [('comparison', rows), ('train_distances', training)]:
            (directory/f'{name}.json').write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
