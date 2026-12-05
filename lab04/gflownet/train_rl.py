"""Run the student's unchanged pure REINFORCE update on the paired schedule."""
import json
import numpy as np
import torch
from .protocol import CFG, RESULTS, ROUNDS, SEED, batches, cases, evaluator, rl_model
from train import train_step


def main(rounds=ROUNDS, output=RESULTS, checkpoint=None):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    training, _ = cases()
    ev = [evaluator(c) for c in training]
    net = rl_model()
    opt = torch.optim.Adam(net.parameters(), lr=CFG.learning_rate)
    rng = np.random.default_rng(SEED)
    history = []
    for step, ids in enumerate(batches(len(training), rounds),1):
        info = train_step(net,opt,[training[i] for i in ids],[ev[i] for i in ids],
                          CFG,CFG.regimes['rl'],rng,torch.device('cpu'))
        history.append({k:info[k] for k in ('valid','count','loss','J')})
        if checkpoint is not None:
            checkpoint(step, net)
        if step==1 or step%14==0:
            print(step, info['loss'], flush=True)
    torch.save(net.state_dict(), output/'reinforce.pt')
    (output/'reinforce_training.json').write_text(json.dumps(history))


if __name__=='__main__':
    main()
