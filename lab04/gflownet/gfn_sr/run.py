"""Train a separate TB policy per dataset. Run formulas first and measurements second."""
import argparse
from collections import Counter
import json

import numpy as np
import torch

from ..compare import assess
from ..protocol import RESULTS, SEED, cases
from ..terminal_reward import AdaptiveBaseline
from lab4_core.network.graph import INPUTS
from .measurements import load, NAMES
from .student_score import StudentScore
from .tree import Grammar, Policy
from .fit import Fitter, mse, formula

DEST = RESULTS/'gfn_sr'
PHYSICS = ('t05_spring_measurement','t09_pendulum_measurement')
BATCH, STEPS, POST = 64, 64, 1024


def datasets(stage):
    if stage=="measurements":
        return [load(i) for i in range(len(NAMES))]
    source, held = cases()
    return held if stage=='formulas' else [next(t for t in source if t['name']==name) for name in PHYSICS]


def prepare(task):
    if "compact" in task:
        return task["compact"]
    cols = [INPUTS.index(v) for v in task['inputs']]
    splits = {s:(np.array(x[:,cols],dtype=float),y[:,0].astype(float)) for s,(x,y) in task['splits'].items()}
    x,y = splits['train']
    xscale, yscale = np.ones(x.shape[1]), 1.
    if task['kind']=='measurement':
        xscale = np.sqrt(np.mean(x*x,0))
        if task['name']==PHYSICS[1]:
            xscale[0]=1.  # Keep the measured angle in radians.
        yscale = float(np.sqrt(np.mean(y*y)))
    return {s:(x/xscale, y/yscale) for s,(x,y) in splits.items()},xscale,yscale


def run(stage,index,reward='rmse', scores_only=False):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    task=datasets(stage)[index]
    splits,xscale,yscale=prepare(task)
    variables=tuple(task['inputs']) if stage!='physics' else ('Q','V')
    policy=Policy(Grammar(variables))
    opt=torch.optim.Adam(policy.parameters(),lr=5e-4)
    fitter=Fitter(*splits['train'],variables,SEED)
    judge=StudentScore(task,splits,variables) if reward=='j' else None
    baseline=AdaptiveBaseline()
    history=[]
    for step in range(STEPS):
        trees,trace=policy.draw(BATCH)
        if judge:
            records=[judge.score(t,fitter.fit(t)) for t in trees]
            losses=[r['J'] if r else None for r in records]
        else:
            losses=[fitter.fit(t)[0] for t in trees]
        raw=[0. if e is None else 1/(1+np.sqrt(e)) for e in losses]
        log_r=torch.tensor(baseline.log_rewards(raw),dtype=torch.float32)
        loss=(policy.log_z+policy.log_forward(trace)-log_r).square().mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        history.append({'step':step+1,'tb':loss.item(),'valid':sum(e is not None for e in losses)})
    training_set=set(fitter.cache)
    torch.manual_seed(SEED+10000+index)
    draws=[]
    for _ in range(POST//BATCH):
        batch,_=policy.draw(BATCH)
        draws.extend(batch)
        for t in batch:
            fitter.fit(t)
    counts=Counter(draws)
    def val(tree):
        err,c=fitter.cache[tree]
        if err is None:
            return float('inf')
        v=mse(tree,*splits['validation'],variables,c)
        return float('inf') if v is None else v
    pool=sorted(training_set|set(draws))
    winner=min(pool,key=lambda t:(val(t),len(t),t))
    mode=counts.most_common(1)[0][0]
    best_post=min(counts,key=lambda t:(val(t),len(t),t))
    def describe(t):
        train_err,c=fitter.cache[t]
        record=dict(prefix=t,formula=formula(t,c),constants=c,count=counts[t],
                    train_mse=None if train_err is None else train_err*yscale**2)
        for split in ('validation','test'):
            e=mse(t,*splits[split],variables,c) if train_err is not None else None
            record[split+'_mse']=None if e is None else e*yscale**2
        return record
    gallery=[dict(describe(t),draws=[j+1 for j,g in enumerate(draws[:10]) if g==t])
             for t in dict.fromkeys(draws[:10])]
    ref=task.get('new_reference') or assess(task['reference'],task)
    ytest=splits['test'][1]*yscale
    mean=splits['train'][1].mean()*yscale
    folder=(DEST if reward=='rmse' else DEST/'student_j')/stage/task['name']
    folder.mkdir(parents=True,exist_ok=True)
    result=dict(reward=reward,winner_J=judge.score(best_post,fitter.cache[best_post]) if judge else None,task=task['name'],stage=stage,description=task['description'],variables=variables,
                xscale=xscale.tolist(),yscale=yscale,rows={s:len(y) for s,(_,y) in splits.items()},
                seed=SEED,draw_seed=SEED+10000+index,steps=STEPS,batch=BATCH,post=POST,
                training_distinct=len(training_set),post_distinct=len(counts),pool_distinct=len(pool),
                reference=ref,constant_test_mse=float(np.mean((ytest-mean)**2)),
                mode=describe(mode),best_post=describe(best_post),best_validation=describe(winner),
                first10=gallery,post_counts=[{'prefix':t,'n':n} for t,n in counts.most_common()],
                history=history)
    if scores_only:
        saved=json.loads((folder/'result.json').read_text())
        for key in ('post_counts','best_post','first10'):
            if saved[key] != json.loads(json.dumps(result[key])):
                raise ValueError(f"Replay differs from the stored {key} for {folder}")
    scores=[]
    for tree,count in counts.most_common():
        candidate=describe(tree)
        scores.append(dict(prefix=tree,n=count,validation_mse=candidate['validation_mse'],
                           test_mse=candidate['test_mse']))
    (folder/'post_scores.json').write_text(json.dumps(scores,allow_nan=False,separators=(',',':'))+'\n')
    if scores_only:
        return
    (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
    torch.save(policy.state_dict(),folder/'policy.pt')
    print(task['name'],result['best_validation']['test_mse'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('formulas','physics','measurements'))
    parser.add_argument('index',type=int)
    parser.add_argument('--reward',choices=('rmse','j'),default='rmse')
    parser.add_argument('--scores-only',action='store_true',
                        help='Replay and verify the archived draws before writing only post_scores.json.')
    args=parser.parse_args()
    run(args.stage,args.index,args.reward,args.scores_only)
