"""Standalone gallery of actual sampled DAGs, laid out with Graphviz dot."""
import base64
from html import escape
import json
import os
import shutil
import subprocess

from .protocol import ROOT
from lab4_core.network.graph import NODE_START, SOURCES, WEIGHT_START


def dot_source(serial, outputs, parameters, component_names=None):
    nodes, roots = serial['nodes'], serial['roots']
    inputs = component_names if component_names is not None else SOURCES[:WEIGHT_START]
    sources = list(inputs) + list(parameters)
    used = set(roots) | {k for _, a, b in nodes for k in (a, b) if k >= 0}
    lines = ['digraph G {', 'graph [rankdir=TB, bgcolor="transparent", nodesep=.22, ranksep=.26, pad=.12, ordering=in];',
             'node [fontname="Arial", fontsize=13, height=.29, margin=".09,.03", shape=box, style="rounded,filled", color="#94a3b8", fillcolor="#ffffff", fontcolor="#152936"];',
             'edge [fontname="Arial", fontsize=9, color="#748997", fontcolor="#314552", arrowsize=.57];']
    for i in sorted(k for k in used if k < NODE_START):
        color = '#fbdfad' if i >= len(inputs) else '#dceff7'
        lines.append(f'n{i} [label={json.dumps(sources[i])}, fillcolor="{color}"];')
    for i, (op, a, b) in enumerate(nodes, NODE_START):
        label = {'ADD':'+', 'SUB':'−', 'MUL':'×', 'DIV':'÷', 'SCALE':'scale', 'SQUARE':'u²',
                 'NEG':'−u', 'LOG':'log', 'LOG1P':'log(1 + u)', 'SIN':'sin', 'ID':'id'}[op]
        lines.append(f'n{i} [label="{label}"];')
        if a == b:
            lines.append(f'n{a} -> n{i} [label="1, 2"];')
        else:
            for port, arg in enumerate((a, b), 1):
                if arg >= 0:
                    attr = f' [label="{port}"]' if op in ('DIV', 'SUB') else ''
                    lines.append(f'n{arg} -> n{i}{attr};')
    for j, root in enumerate(roots):
        lines.extend([f'o{j} [label={json.dumps(outputs[j])}, fillcolor="#176b66", color="#176b66", fontcolor="white"];',
                      f'n{root} -> o{j};'])
    return '\n'.join(lines+['}'])


def dot_program():
    binary = os.environ.get('GRAPHVIZ_DOT') or shutil.which('dot')
    if binary:
        return binary
    local = ROOT/'tmp/lab04_gfn/graphviz-env/bin/dot'
    if local.is_file():
        return str(local)
    raise FileNotFoundError('Install Graphviz or set GRAPHVIZ_DOT to its dot executable.')


def graph_svg(item, row, binary):
    result = subprocess.run([binary, '-Tsvg'], input=dot_source(item['graph'], row['outputs'], row['parameters'], row.get('component_names')),
                            text=True, capture_output=True, check=True)
    return result.stdout[result.stdout.index('<svg'):]


def fmt(value):
    return '—' if value is None else f'{value:.4g}'


def gallery_cards(row, binary):
    cards = []
    for g in row['groups']:
        svg = graph_svg(g, row, binary)
        encoded = base64.b64encode(svg.encode()).decode()
        src = 'data:image/svg+xml;base64,'+encoded
        numbers = ', '.join(map(str,g['draws']))
        err = 'MSE на test '+fmt(g['test_mse']) if 'test_mse' in g else escape(g['reason'])
        weights = ', '.join(f'{escape(k)} = {v:.4g}' for k,v in g.get('weights',{}).items())
        cards.append(f"""<article><header><b>{g['count']} из {row['n']}</b><span>Генерации № {numbers}</span></header>
        <button class="zoom" type="button" aria-label="Увеличить граф"><img src="{src}" alt="Граф для генераций {numbers}" loading="lazy"></button>
        <footer><strong>{err}</strong><details><summary>Формула и коэффициенты</summary>
        <code>{escape(g['formula'])}</code><p>{weights}</p><p>Расстояние до эталона {fmt(g['distance'])}</p></details></footer></article>""")
    return ''.join(cards)


CSS = """
*{box-sizing:border-box}body{margin:0;font:16px/1.45 system-ui,sans-serif;color:#1a323a;background:#f4f6f4}main{max-width:1240px;margin:auto;padding:30px 24px 64px}h1{font-size:clamp(24px,4.2vw,43px);margin:0 0 8px;letter-spacing:-.035em}main>p{max-width:83ch}nav{display:flex;gap:16px;flex-wrap:wrap;margin:24px 0;padding:16px 0;border-block:1px solid #c5d2ce}label{display:grid;gap:4px;font-size:.86rem;color:#345453}select,button{font:inherit;padding:.55em;border:1px solid #91a8a2;border-radius:6px;background:white;color:#173f38}h2{margin:22px 0 2px}.meta{margin:8px 0 16px;color:#345453}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,390px),1fr));gap:14px}article{display:flex;flex-direction:column;background:white;border:1px solid #c9d5d1;border-radius:10px;min-width:0}header,footer{padding:12px 16px}header{display:flex;align-items:center;justify-content:space-between;gap:8px;border-bottom:1px solid #e3e9e7}header b{color:#0d615b}header span{font-size:.85rem;color:#50646c}.zoom{display:grid;place-items:center;cursor:zoom-in;width:100%;background:white;border:0;padding:0}.zoom img{width:100%;height:350px;object-fit:contain;padding:8px}footer{border-top:1px solid #e3e9e7;font-size:.87rem}summary{cursor:pointer;color:#166a63;margin-top:6px}code{overflow-wrap:anywhere}dialog{max-width:96vw;max-height:96vh;padding:15px;background:white;color:#172d32;border:1px solid #9bb4b0;border-radius:8px}dialog::backdrop{background:#233b43bb}dialog button{position:sticky;top:0;float:right}dialog img{display:block;min-width:min(85vw,700px);max-width:100%;height:auto;max-height:none}.hint{font-size:.93rem}section[hidden]{display:none}
"""
JS = """
const task=document.querySelector('#task'), reward=document.querySelector('#reward'), dlg=document.querySelector('dialog');
function select(){const key=reward.value+'-'+task.value; document.querySelectorAll('section').forEach(s=>s.hidden=s.id!==key);if(location.hash!=='#'+key){try{history.replaceState(null,'','#'+key)}catch{location.hash=key}}}
function restore(){const s=document.getElementById(location.hash.slice(1)); if(s?.tagName==='SECTION'){task.value=s.dataset.task;reward.value=s.dataset.reward} select()}
task.onchange=reward.onchange=select;window.addEventListener('hashchange',restore);restore();
document.addEventListener('click',e=>{const a=e.target.closest('.zoom');if(a){e.preventDefault();dlg.querySelector('img').src=a.querySelector('img').src;dlg.showModal()}});dlg.querySelector('button').onclick=()=>dlg.close();
"""


def render(records, folder, labels=None):
    binary = dot_program()
    sections = []
    options = []
    if labels is None:
        labels = {'rmse':'RMSE', 'j':'J', 'j_data':'J по данным'}
    reward_options = ''.join(f'<option value="{mode}">{labels[mode]}</option>'
                             for mode in dict.fromkeys(r['mode'] for r in records))
    for row in records:
        mode, case = row['mode'], row['case']
        if mode == records[0]['mode']:
            options.append(f'<option value="{case}">{escape(row["reference"])}</option>')
        label = labels[mode]
        sections.append(f"""<section id="{mode}-{case}" data-reward="{mode}" data-task="{case}">
        <h2>{escape(row['reference'])}</h2><div class="meta">Награда по {label} · Разных графов {len(row['groups'])} из 10 ·
        Вычислимых прогнозов {row['valid']} из 10 · Точных совпадений с эталоном {row['exact']} из 10</div>
        <div class="grid">{gallery_cards(row,binary)}</div></section>""")
    input_kind = 'входная переменная' if all(r.get('allow_literals') is False for r in records) else 'вход или константа'
    if records[0].get('component_names'):
        input_kind = 'компонента расширенного уравнения'
    content = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Выборки GFlowNet — графы уравнений</title><style>{CSS}</style><main><h1>Какие графы генерирует GFlowNet?</h1>
    <p>По 10 независимых генераций на задачу и награду. На каждой карточке указано, сколько раз встретилась структура в этой выборке.</p>
    <nav><label>Эталонная формула<select id="task">{''.join(options)}</select></label><label>Награда<select id="reward">{reward_options}</select></label></nav>
    <p class="hint">Читайте схему сверху вниз. Голубой узел — {input_kind}, жёлтый — коэффициент, зелёный — выход. Цифры на стрелках обозначают позиции аргументов. Нажмите на схему, чтобы увеличить.</p>
    {''.join(sections)}</main><dialog><button aria-label="Закрыть">Закрыть</button><img alt="Увеличенный граф"></dialog><script>{JS}</script></html>"""
    (folder/'gallery.html').write_text(content)
