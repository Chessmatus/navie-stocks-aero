import numpy as np
import pytest
import torch

from .gnn import GraphPolicy
from .log1p import executable_graph
from .per_equation import schema_for
from .protocol import cases, evaluator
from .terminal_gallery import dot_source
from .terminal_report import assess_samples
from dataclasses import asdict
from lab4_core.network.graph import Graph, INPUTS, NODE_START, WEIGHT_START, graph_distance


def test_log1p_is_one_action_on_an_input_variable():
    policy = GraphPolicy()
    schema = dict(inputs=('x', 'y'), outputs=('f',), parameter_names=('a', 'b'))
    y = INPUTS.index('y')
    i = NODE_START
    graph = executable_graph((('LOG1P', y, -1),), (i,))
    trace = []
    with torch.no_grad():
        sampled, _, _, _ = policy.sample(schema, replay=graph, stop_trace=trace)
    assert sampled == graph and [s['action'] for s in trace] == ['LOG1P', 'STOP']
    assert graph.matrix(('f',))[0].sum() == 2  # One input edge and one output edge.
    assert 'log(1 + u)' in dot_source(asdict(graph), ['f'], ['a', 'b'])
    table = np.zeros((3, len(INPUTS)))
    table[:, y] = [-.5, 0, 1.e-18]
    np.testing.assert_array_equal(graph.design(table)[0][:, 0], np.log1p(table[:, y]))
    for invalid in (-1., -1.5):
        table[0, y] = invalid
        assert graph.design_result(table) == (None, 'LOG1P вне области определения')
    with pytest.raises(ValueError, match='outside the forward support'):
        policy.sample(schema, replay=Graph((('SQUARE', y, -1), ('LOG1P', i, -1)), (i+1,)))


def test_logarithmic_benchmark_graph_replay_reward_and_report():
    task = next(t for t in cases()[1] if t['name'].endswith('square_difference_log'))
    x, y = (INPUTS.index(v) for v in ('x','y'))
    i, a = NODE_START, WEIGHT_START
    graph = executable_graph((('SUB', x, y), ('SQUARE', i, -1), ('SCALE', i+1, a),
                              ('LOG1P', y, -1), ('SCALE', i+3, a+1), ('ADD', i+2, i+4)), (i+5,))
    policy = GraphPolicy()
    sampled, log_pf, _, _ = policy.sample(schema_for(task), replay=graph)
    assert sampled == graph and torch.isfinite(log_pf)
    assert graph_distance(graph, task['reference']) == 0
    for split, _ in task['splits'].values():
        left, right = graph.design(split), task['reference'].design(split)
        np.testing.assert_allclose(left[1], right[1], atol=1e-15)
    assert evaluator(task).evaluate(graph)['valid']
    row = dict(case=task['name'], groups=[dict(graph=asdict(graph), draws=list(range(1,11)))])
    assess_samples([row], [task])
    assert row['exact'] == row['valid'] == 10
