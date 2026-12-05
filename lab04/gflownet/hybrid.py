"""Compare supervised and rank-based training with and without trajectory balance."""
import argparse
from dataclasses import asdict
import json

import numpy as np
import torch
from torch.nn import functional as F

from .compare import assess, without_answers
from .policy import COMMUTATIVE, FlowPolicy, GraphState
from .protocol import CFG, DRAWS, RESULTS, SEED, TEMPERATURE, batches, cases, evaluator
from data.loader import contexts
from lab4_core.losses.rl.reinforce import reinforce_loss
from lab4_core.network.graph import BINARY, NODE_START, graph_distance


def teacher_graph(task):
    """Share repeated subexpressions and follow the forward policy's operand order."""
    ref = task['reference']
    state = GraphState(task, CFG.max_ops)
    keys = {i:i for i in state.keys}
    known = {}
    for i, (op, first, second) in enumerate(ref.nodes, NODE_START):
        a, b = keys[first], keys[second] if second >= 0 else -1
        if op in COMMUTATIVE and b < a:
            a, b = b, a
        action = (op, a, b)
        if action not in known:
            known[action] = state.add(*action)
        keys[i] = known[action]
    roots = [keys[root] for root in ref.roots]
    assert set(roots) == state.sinks and len(roots) == len(set(roots))
    graph = state.as_graph(roots)
    assert graph_distance(graph, ref) == 0.
    count = 1 + sum(2 + (op in BINARY) for op, _, _ in graph.nodes) + len(roots) - 1
    return graph, count


@torch.no_grad()
def evaluate(model, heldout):
    model.eval()
    graphs = []
    for task in heldout:
        public = without_answers(task)
        ctx = model.encoder(torch.from_numpy(contexts([public], CFG.context_rows)))
        graphs.append(model.draw(ctx[0], public, greedy=True)[0])
    rows = []
    for graph, task in zip(graphs, heldout, strict=True):
        quality, _ = evaluator(without_answers(task)).quality(graph)
        rows.append(dict(case=task['name'], reference=task['description'], graph=asdict(graph),
                         validation_mse=None if quality is None else quality[1], **assess(graph, task)))
    return rows


def batch_losses(model, mode, ctx, ids, tasks, teachers, judges, tokens):
    guided, forwards, entropies, gaps, scores = [], [], [], [], []
    for h, i, task in zip(ctx, ids, tasks, strict=True):
        teacher, _ = teachers[i]
        _, logp, _, _ = model.draw(h, task, replay=teacher)
        guided.append(logp)
        for _ in range(DRAWS):
            entropy = []
            graph, logp, logb, _ = model.draw(h, task, entropies=entropy)
            score = judges[i].evaluate(graph)
            forwards.append(logp)
            entropies.append(torch.stack(entropy).mean())
            scores.append(score)
            if mode == 'hybrid_tb':
                gaps.append(model.log_z(h).squeeze(-1) + logp - logb + score['J']/TEMPERATURE)
    ce = -torch.stack(guided).sum()/tokens
    rl, info = reinforce_loss(torch.stack(forwards), torch.stack(entropies), scores, DRAWS,
                              CFG.reward_mode, CFG.entropy_weight)
    balance = ctx.new_zeros(())
    if gaps:
        residual = torch.stack(gaps)
        balance = F.smooth_l1_loss(residual, torch.zeros_like(residual))
    return ce, rl, balance, info


def train(mode, rounds, student_budget=False):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    training, heldout = cases()
    teachers = [teacher_graph(case) for case in training]
    judges = [evaluator(case) for case in training]
    model = FlowPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=CFG.learning_rate)
    history = []
    schedule = ([range(len(training))] * 1000 if student_budget else batches(len(training), rounds))
    for step, ids in enumerate(schedule, 1):
        tasks = [training[i] for i in ids]
        tables = torch.from_numpy(contexts(tasks, CFG.context_rows, rng))
        tokens = sum(teachers[i][1] for i in ids)
        stats = dict(step=step, ce=0., rl=0., tb=0., valid=0, tasks_with_signal=0)
        optimizer.zero_grad(set_to_none=True)
        # Accumulate the full-batch gradient while retaining at most four tasks' graphs.
        for start in range(0, len(ids), 4):
            part = slice(start, start + 4)
            ctx = model.encoder(tables[part])
            ce, rl, balance, info = batch_losses(
                model, mode, ctx, ids[part], tasks[part], teachers, judges, tokens)
            weight = len(tasks[part])/len(tasks)
            loss = ce + weight*(5*rl + balance)
            loss.backward()
            stats['ce'] += ce.item()
            stats['rl'] += weight*rl.item()
            stats['tb'] += weight*balance.item()
            stats['valid'] += info['valid']
            stats['tasks_with_signal'] += info['tasks_with_signal']
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        history.append(stats)
        if step == 1 or step % 25 == 0:
            print(mode, history[-1], flush=True)
    directory = RESULTS/'hybrid'/str(step)/mode
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory/'model.pt')
    for name, obj in [('history', history), ('greedy', evaluate(model, heldout))]:
        (directory/f'{name}.json').write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('hybrid', 'hybrid_tb'))
    parser.add_argument('--student-budget', action='store_true', help='1000 updates on all 28 tasks each')
    parser.add_argument('--rounds', type=int, default=60)
    args = parser.parse_args()
    train(args.mode, args.rounds, args.student_budget)
