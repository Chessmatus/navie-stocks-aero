"""Freeze all selections using validation before revealing references or test rows."""
from dataclasses import asdict
import json
import numpy as np
import torch
from .protocol import CFG, RESULTS, SEED, TEST_DRAWS, cases, evaluator, rl_model
from .policy import FlowPolicy
from data.loader import contexts, source_masks
from lab4_core.network.graph import Graph, graph_distance
from lab4_core.losses.rl.graph_loss import fit_graph, predict
from train import select_validation_candidate


def without_answers(case):
    visible={key:case[key] for key in ('name','inputs','outputs','parameter_names',
                                       'frames','zero_columns','context_train')}
    visible['splits']={part:case['splits'][part] for part in ('train','validation')}
    return visible


@torch.no_grad()
def proposals(method,model,case):
    ctx=model.encoder(torch.from_numpy(contexts([case],CFG.context_rows)))
    if method=='flow':
        graphs=[model.draw(ctx[0],case,greedy=True)[0]]
        graphs.extend(model.draw(ctx[0],case,sampling_temperature=1.2)[0] for _ in range(TEST_DRAWS))
    else:
        graphs=model.build_graphs(ctx,[1],greedy=True,**source_masks([case])).graphs
        for _ in range(TEST_DRAWS//8):
            sample=model.build_graphs(ctx.repeat(8,1),[1]*8,temperature=1.2,**source_masks([case],8))
            graphs.extend(sample.graphs)
    return graphs


def freeze(heldout, source=RESULTS, output=RESULTS, draw_seed=10000+SEED):
    manifest=[]
    for method,model in [('flow',FlowPolicy()),('reinforce',rl_model())]:
        model.load_state_dict(torch.load(source/f'{method}.pt',weights_only=True))
        model.eval()
        for i,case in enumerate(heldout):
            public=without_answers(case)
            torch.manual_seed(draw_seed+i)
            graphs=proposals(method,model,public)
            judge=evaluator(public)
            best=select_validation_candidate(judge,graphs)
            rows=[]
            for g in graphs:
                quality,reason=judge.quality(g)
                rows.append(dict(graph=asdict(g), reason=reason,
                                 selection_cost=None if quality is None else
                                 quality[1]/judge.energy+CFG.lambda_edges*quality[2]))
            manifest.append(dict(method=method,name=case['name'], proposals=rows,
                                 selected=None if best is None else graphs.index(best[0])))
    path=output/'selection.json'
    path.write_text(json.dumps(manifest,separators=(',',':'),allow_nan=False))
    return json.loads(path.read_text())


def assess(graph,case):
    record=dict(distance=graph_distance(graph,case['reference']),
                formula=graph.formulas(case['outputs'],parameter_names=case['parameter_names'])[0])
    fit,reason=fit_graph(graph,*case['splits']['train'],require_identifiable=True)
    if reason:
        return dict(**record,reason=reason)
    xt,yt=case['splits']['test']
    output,reason=predict(graph,xt,fit)
    if reason:
        return dict(**record,reason=reason)
    score=evaluator(case).evaluate(graph)
    record['J_reference']=score['J'] if score['valid'] else None
    record['J_invalid_reason']=score.get('reason')
    record['test_rel_l2']=float(np.linalg.norm(output-yt)/np.linalg.norm(yt))
    record['test_mse']=float(np.mean((output-yt)**2))
    record['weights']={case['parameter_names'][j]:float(w) for j,w in zip(fit.ids,fit.weights)}
    return record


def main(source=RESULTS, output=RESULTS, draw_seed=10000+SEED):
    torch.set_num_threads(1)
    _,test=cases()
    lookup={case['name']:case for case in test}
    fixed=freeze(test, source, output, draw_seed)
    records=[]
    for trial in fixed:
        case=lookup[trial['name']]
        summary=dict(case=case['name'],reference=case['description'],method=trial['method'],
                     valid=sum(r['selection_cost'] is not None for r in trial['proposals']))
        for label,i in [('greedy',0),('best',trial['selected'])]:
            if i is None:
                summary[label]=None
                continue
            row=trial['proposals'][i]
            g=Graph(tuple(map(tuple,row['graph']['nodes'])),tuple(row['graph']['roots']))
            summary[label]=dict(**assess(g,case),selection_cost=row['selection_cost'],proposal=i)
        records.append(summary)
        print(summary['method'],case['name'],summary['best'],flush=True)
    (output/'comparison.json').write_text(json.dumps(records,allow_nan=False,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    main()
