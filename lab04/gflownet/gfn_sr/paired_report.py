"""Verify algebraic simplifications against all splits and export the 22 final winners."""
import base64
import json
from html import escape
import numpy as np
import sympy as sp

from .fit import evaluate, BINARY
from .report import svg
from .run import DEST, datasets, prepare

OUT = DEST/'paired'
TITLES = ['Квадрат','Квадрат и линейный член','Квадрат разности и логарифм',
          'Рациональная сумма','Произведение','Квадрат разности','Пружина','Маятник',
          'След ротора','Затухание СВЧ','Фаза СВЧ']
TARGETS = ['a x²','a x² + b y','a(x−y)² + b ln(1+y)','a(x+y)/(1+x²)','xy',
           'a(x−y)²','q̈ = kq + d q̇','q̈ = k sin(q) + d q̇',
           '∂w/∂z = −∂u/∂x − ∂v/∂y','α = a√U + bU','β = a√U + bU']
UF = dict(sin=sp.sin,cos=sp.cos,exp=sp.exp,log=sp.log,sqrt=sp.sqrt,square=lambda x:x**2)
BF = {'+':lambda x,y:x+y,'-':lambda x,y:x-y,'*':lambda x,y:x*y,'/':lambda x,y:x/y}

def simplify(tree,variables,scale,splits):
    # Retain every decimal digit of the fitted constants throughout the algebra.
    tokens=iter(tree['prefix'])
    constants=iter(tree['constants'])
    symbols={v:sp.Symbol(v,real=True) for v in variables}
    def read():
        op=next(tokens)
        if op=='C':
            return sp.Rational(str(next(constants)))
        if op in BINARY:
            return BF[op](read(),read())
        if op in UF:
            return UF[op](read())
        return symbols[op]
    expr=read()*sp.Rational(str(scale))
    candidates=[expr,sp.factor_terms(expr),sp.expand_mul(expr)]
    if not expr.has(sp.sin,sp.cos,sp.exp,sp.log):
        candidates.append(sp.cancel(expr))
    def readable(e):
        return len(sp.sstr(sp.N(e,6)))
    best=min(candidates,key=readable)
    fun=sp.lambdify(list(symbols.values()),best,modules='numpy')
    for x,y in splits.values():
        calc=np.broadcast_to(fun(*x.T),(len(y),))
        raw=evaluate(tree['prefix'],x,variables,tree['constants'])*scale
        np.testing.assert_allclose(calc,raw,atol=1e-9*max(1.,scale),rtol=1e-9)
    return best

def build():
    (OUT/'trees').mkdir(parents=True,exist_ok=True)
    items=[]
    sections=[]
    for stage in ('formulas','physics','measurements'):
        for task in datasets(stage):
            splits,_,_=prepare(task)
            i=len(items)//2
            cards=[]
            for reward,base in [('rmse',DEST),('j',DEST/'student_j')]:
                src=base/stage/task['name']/'result.json'
                r=json.loads(src.read_text()); t=r['best_post']
                assert r['post']==sum(z['n'] for z in r['post_counts'])==1024
                assert next(z['n'] for z in r['post_counts'] if z['prefix']==t['prefix'])==t['count']
                for split,(x,y) in splits.items():
                    pred=evaluate(t['prefix'],x,r['variables'],t['constants'])
                    measured=float(np.mean((pred-y)**2)*r['yscale']**2)
                    np.testing.assert_allclose(measured,t[split+'_mse'],rtol=1e-9,atol=1e-14)
                expr=simplify(t,tuple(r['variables']),r['yscale'],splits)
                expr_show=expr.xreplace({v:sp.Float(v,6) for v in expr.atoms(sp.Rational) if v.q>1000})
                # A final decimal pass also rounds numeric multipliers within functions.
                expr_show=expr_show.replace(lambda v:isinstance(v,sp.Pow) and v.is_number, lambda v:sp.N(v,8))
                expr_show=expr_show.xreplace({v:sp.Float(v,6) for v in expr_show.atoms(sp.Float)})
                stem=f'{i+1:02d}_{reward}'
                name='trees/'+stem+'.svg'
                image=svg(t)
                (OUT/name).write_bytes(base64.b64decode(image.split(',',1)[1]))
                test=splits['test'][1]*r['yscale']
                obs_mse=float(np.mean(test**2))
                detail=dict(name=task['name'],title=TITLES[i],target=TARGETS[i],reward=reward,
                            tree=name,winner=t,simplified=sp.sstr(expr_show),latex=sp.latex(expr_show),
                            simplified_full=sp.sstr(sp.N(expr,16)),physical_output_scale=r['yscale'],
                            variables=r['variables'],input_scales=r['xscale'],
                            split_rows=r['rows'],reference=r['reference'],post_distinct=r['post_distinct'],
                            test_rel_rmse=float(np.sqrt(t['test_mse']/obs_mse)),
                            result=str(src.relative_to(DEST)),winner_J=r.get('winner_J'))
                items.append(detail)
                fmt=lambda z:format(z,'.7g')
                cards.append(f'<article><h3>Награда {reward.upper()}</h3><img src="{image}" alt="Дерево {TITLES[i]}">'
                             f'<p><b>После подбора и упрощения</b><br><code>{escape(detail["simplified"])}</code></p>'
                             f'<p>Коэффициенты листьев по порядку обхода: {", ".join(map(fmt,t["constants"])) or "нет"}. '
                             f'Частота {t["count"]}/1024. Различных деревьев {r["post_distinct"]}.</p>'
                             f'<p>MSE train {fmt(t["train_mse"])} · validation {fmt(t["validation_mse"])} · test {fmt(t["test_mse"])}.</p></article>')
            r=items[-1]
            scales=', '.join(f'{v}: {s:.7g}' for v,s in zip(r['variables'],r['input_scales']))
            sections.append(f'<section><h2>{TITLES[i]}</h2><p>Эталон: {TARGETS[i]}. MSE эталона на test: {r["reference"]["test_mse"]:.7g}. '
                            f'Делители входов ({escape(scales)}). Коэффициент перевода выхода дерева в единицы измерений: {r["physical_output_scale"]:.7g}. '
                            'Упрощённая формула уже включает этот коэффициент.</p><div>'+''.join(cards)+'</div></section>')
    (OUT/'winners.json').write_text(json.dumps(items,ensure_ascii=False,indent=2,allow_nan=False))
    (OUT/'gallery.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Деревья из финальной генерации</title>
<style>body{font:17px/1.5 system-ui;color:#193b47;background:#faf9f6;margin:auto;max-width:1500px;padding:3vw}section{border-top:1px solid #a8b8bc;margin-top:2em}section div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:2em}article{background:white;padding:1.1em}img{width:100%;height:340px;object-fit:contain}code{overflow-wrap:anywhere}h1,h2,h3{line-height:1.2}</style>
<h1>Какие формулы выбраны из 1024 деревьев</h1><p>Одна задача и две отдельно обученные политики на раздел. В каждом опыте минимум MSE на validation определяет победителя. Test используется после выбора. Подписи графа округлены. Алгебраические сокращения действуют в области определения исходного дерева. В формулах ** обозначает степень, log — натуральный логарифм, Abs — модуль.</p>
<p>Q и V — координата и скорость, поделённые на указанные масштабы; для маятника Q — угол в радианах. A и B — ∂u/∂x и ∂v/∂y после деления на общий масштаб. U = f/(10 ГГц). Для СВЧ оба канала подобраны независимо.</p>'''+''.join(sections)+'</html>')
    return items

if __name__=='__main__':
    build()
