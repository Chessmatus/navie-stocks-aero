"""Conditional trajectory balance with fixed uniform backward policy."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from .protocol import CFG, DRAWS, RESULTS, ROUNDS, SEED, TEMPERATURE, batches, cases, evaluator
from .policy import FlowPolicy
from data.loader import contexts


def main(rounds=ROUNDS, output=RESULTS, checkpoint=None):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    training,_=cases()
    ev=[evaluator(c) for c in training]
    model=FlowPolicy()
    optimizer=torch.optim.Adam(model.parameters(),lr=CFG.learning_rate)
    history=[]
    for step,ids in enumerate(batches(len(training), rounds),1):
        tasks=[training[i] for i in ids]
        context=model.encoder(torch.from_numpy(contexts(tasks,CFG.context_rows,rng)))
        z=model.log_z(context).flatten()
        gaps, scores = [], []
        for k,(index,task) in enumerate(zip(ids,tasks)):
            for _ in range(DRAWS):
                graph,forward,backward,_=model.draw(context[k],task)
                score=ev[index].evaluate(graph)
                # Direct log reward avoids exp underflow for the student's large finite J.
                gap=z[k]+forward-backward+score['J']/TEMPERATURE
                gaps.append(gap)
                scores.append(score)
        gap=torch.stack(gaps)
        # Robust TB: the unique per-path minimum is still zero log-balance residual.
        loss=F.smooth_l1_loss(gap,torch.zeros_like(gap))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(valid=sum(s['valid'] for s in scores),count=len(scores),
                            loss=loss.item(),median_abs_gap=gap.detach().abs().median().item()))
        if checkpoint is not None:
            checkpoint(step, model)
        if step==1 or step%14==0:
            print(step,history[-1],flush=True)
    torch.save(model.state_dict(),output/'flow.pt')
    (output/'flow_training.json').write_text(json.dumps(history))


if __name__=='__main__':
    main()
