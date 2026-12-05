import math

import pytest

from .protocol import CFG, cases, evaluator
from .terminal_reward import score_function


def test_only_edge_cost_changes():
    task = cases()[1][0]
    graph = task['reference']
    base = evaluator(task).evaluate(graph)
    edges = int(graph.matrix(task['outputs'])[0].sum())
    assert base['valid'] and edges == base['edges'] > 0
    for weight in (.02, .2):
        record = evaluator(task, edge_weight=weight).evaluate(graph)
        expected = base['J'] + (weight - CFG.lambda_edges) * edges
        assert record['J'] == pytest.approx(expected)
        assert score_function(task, 'j', weight)(graph) == pytest.approx(1/(1+math.sqrt(expected)))
    assert evaluator(task).weights == CFG.weights
    with pytest.raises(ValueError):
        score_function(task, 'rmse', .2)
