import math
import numpy as np
import torch

from .components import ComponentGraph, ComponentPolicy, ComponentState, D, NAMES, canonical_graph, tasks
from .per_equation import schema_for
from .protocol import evaluator
from lab4_core.network.graph import NODE_START, graph_distance


def test_scale_and_disjoint_add_masks_with_uniform_parents():
    schema=schema_for(tasks()[0])
    state=ComponentState(schema,22)
    assert tuple(state.legal()) == ('SCALE',)
    assert np.argwhere(state.legal()['SCALE']).tolist() == [[j,D+j] for j in range(D)]
    left=state.add('SCALE',0,D)
    right=state.add('SCALE',1,D+1)
    assert np.count_nonzero(state.legal()['SCALE'])==D-2
    assert np.argwhere(state.legal()['ADD']).tolist()==[sorted([state.keys.index(left),state.keys.index(right)])]
    graph=state.as_graph([state.add('ADD',left,right)])
    policy=ComponentPolicy()
    with torch.no_grad():
        g,pf,pb,_=policy.sample(schema,replay=graph)
    assert g==graph and torch.isfinite(pf) and pb==-math.log(2)


def test_independent_coefficients_support_and_reordering():
    task=next(t for t in tasks() if t['name'].endswith('square_difference_log'))
    g=task['reference']
    q=evaluator(task).quality(g)[0]
    np.testing.assert_allclose(q[0].weights,[1.3,-2.6,1.3,-.75],atol=.002)
    assert q[2]==4*len(g.terms)-1
    assert NAMES[2] in g.matrix(['f'])[1] and 'θ3' in g.matrix(['f'])[1]
    i=NODE_START
    h=ComponentGraph(g.nodes[:4]+(('ADD',i,i+3),('ADD',i+1,i+2),('ADD',i+4,i+5)),(i+6,))
    assert graph_distance(g,h)==0
