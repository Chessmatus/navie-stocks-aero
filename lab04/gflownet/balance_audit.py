"""Evaluate the same data windows and the same training trajectories at each budget."""
from dataclasses import asdict
import json
import numpy as np
import torch

from .budget import CHECKPOINTS, STUDY
from .policy import FlowPolicy
from .protocol import CFG, RESULTS, TEMPERATURE, cases, evaluator
from data.loader import contexts


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    training, _ = cases()
    models = {}
    for step in CHECKPOINTS:
        model = FlowPolicy().eval()
        path = RESULTS if step == CHECKPOINTS[0] else STUDY/str(step)
        model.load_state_dict(torch.load(path/'flow.pt', weights_only=True))
        models[step] = model

    torch.manual_seed(29017)
    records = []
    fresh = []
    for case_index, case in enumerate(training):
        window = torch.from_numpy(contexts([case], CFG.context_rows))
        embeddings = {step:m.encoder(window)[0] for step,m in models.items()}
        judge = evaluator(case)
        baseline = models[CHECKPOINTS[0]]
        for draw_id in range(16):
            graph, log_pf, _, _ = baseline.draw(embeddings[CHECKPOINTS[0]], case)
            score = judge.evaluate(graph)
            record = dict(case=case['name'], draw=draw_id, graph=asdict(graph), valid=score['valid'], J=score['J'], gaps={})
            for step, model in models.items():
                h = embeddings[step]
                rebuilt, forward, backward, _ = model.draw(h, case, replay=graph)
                assert rebuilt == graph
                if step == CHECKPOINTS[0]:
                    torch.testing.assert_close(forward, log_pf)
                record['gaps'][step] = float(model.log_z(h).item() + forward.item()
                                              - backward + score['J']/TEMPERATURE)
            records.append(record)
        # Fresh draws estimate what each policy actually proposes on a familiar task.
        # The reference remains confined to these 28 training tasks.
        for step, model in models.items():
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(39017 + case_index)
                for _ in range(16):
                    graph, _, _, _ = model.draw(embeddings[step], case)
                    score = judge.evaluate(graph)
                    fresh.append(dict(step=step, case=case['name'], J=score['J'], valid=score['valid']))
    (STUDY/'train_proposals.json').write_text(json.dumps(fresh, allow_nan=False))
    (STUDY/'fixed_trajectories.json').write_text(json.dumps(records, allow_nan=False))
    for step in CHECKPOINTS:
        for mode in ('all','valid','invalid'):
            gaps = [abs(r['gaps'][step]) for r in records
                    if mode=='all' or r['valid']==(mode=='valid')]
            print(step, mode, len(gaps), np.median(gaps))


if __name__=='__main__':
    main()
