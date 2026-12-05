import math

import torch

from . import per_equation_slots as experiment
from .per_equation_slots import OPS, ExpressionPolicy, can_scale
from lab4_core.network.graph import INPUTS, NODE_START


def draw_actions(monkeypatch, decisions):
    actions = iter(decisions)

    def replay(logits):
        i = next(actions)
        logp = logits.log_softmax(-1)
        assert torch.isfinite(logp[i])
        return i, logp[i]

    monkeypatch.setattr(experiment,'choice',replay)
    with torch.no_grad():
        out = ExpressionPolicy().draw()
    assert list(actions) == []
    return out


def test_stop_at_root_and_past_old_limit(monkeypatch):
    graph, _, _, _, trace = draw_actions(monkeypatch,[0,0])
    assert graph.nodes == () and graph.roots == (INPUTS.index('x'),)
    assert len(trace) == 1 and 0 < trace[0] < 1
    graph, _, backward, _, trace = draw_actions(monkeypatch, [1,OPS.index('NEG')]*24+[0,1])
    assert len(graph.nodes) == 24 and backward == 0
    assert len(trace) == 25 and all(0 < p < 1 for p in trace)


def test_two_branches_and_uniform_reverse(monkeypatch):
    # Construct SQUARE(x) + SIN(y) with both frontier operators simultaneously removable.
    actions = [1,OPS.index('ADD'),1,OPS.index('SQUARE'),1,len(OPS)+OPS.index('SIN'),0,0,1]
    graph, _, backward, _, trace = draw_actions(monkeypatch,actions)
    assert graph.nodes[-1] == ('ADD',NODE_START,NODE_START+1)
    assert math.isclose(backward,-math.log(2)) and all(0 < p < 1 for p in trace)


def test_parameter_linearity_in_each_branch():
    ops = {():'MUL',(0,):'SCALE'}
    assert not can_scale((1,),ops,{(0,):None})
    assert not can_scale((0,0),ops,{(0,):None})
    assert can_scale((1,),{():'ADD',(0,):'SCALE'},{(0,):None})
    assert not can_scale((1,),{():'DIV'},{})
