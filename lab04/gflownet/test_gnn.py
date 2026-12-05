import torch

from .gnn import GraphPolicy, adjacency
from .per_equation import IndividualPolicy
from .policy import GraphState, OP
from lab4_core.network.graph import INPUTS

SCHEMA = dict(inputs=('x','y'),outputs=('f',),parameter_names=('a','b'))


def encode(model,state):
    reps = {k:model.sources.weight[k] for k in state.sources+state.weights}
    reps.update({k:model.ops.weight[OP[op]] for k,(op,_,_) in state.nodes.items()})
    return model.encode_nodes(state,reps)


def test_edge_ports_multiplicity_and_reverse():
    m=GraphPolicy()
    x,y=(INPUTS.index(v) for v in ('x','y'))
    def example(a,b,op):
        s=GraphState(SCHEMA,22)
        root=s.add(op,a,b)
        matrix,readout=encode(m,s)
        return matrix[s.keys.index(root)],readout
    assert not torch.allclose(example(x,y,'SUB')[0],example(y,x,'SUB')[0])
    torch.testing.assert_close(example(x,y,'ADD')[1],example(y,x,'ADD')[1])
    s=GraphState(SCHEMA,22)
    node=s.add('MUL',x,x)
    edges=adjacency(s)
    assert edges[0,s.keys.index(node),s.keys.index(x)] == 2
    torch.testing.assert_close(edges[:3],edges[3:].transpose(1,2))


def test_construction_order_does_not_change_logits():
    policy=GraphPolicy()
    x,y=(INPUTS.index(v) for v in ('x','y'))
    def graph(order):
        s=GraphState(SCHEMA,22)
        keys={}
        for op in order:
            keys[op]=s.add(op,x,y)
        s.add('SUB',keys['ADD'],keys['MUL'])
        return s
    for left,right in zip(encode(policy,graph(('ADD','MUL'))),encode(policy,graph(('MUL','ADD')))):
        torch.testing.assert_close(left,right)
    assert GraphPolicy.draw is IndividualPolicy.draw


def test_gnn_is_trained_through_original_action_sequence():
    from lab4_core.network.graph import Graph, NODE_START
    x,y=(INPUTS.index(v) for v in ('x','y'))
    reference=Graph((('SUB',x,y),('NEG',NODE_START,-1)),(NODE_START+1,))
    model=GraphPolicy()
    g,lp,_,_=model.sample(SCHEMA,replay=reference)
    assert g==reference
    (-lp).backward()
    for module in [*model.messages,model.attention]:
        assert torch.isfinite(module.weight.grad).all() and module.weight.grad.abs().sum()>0


def test_size_factor_applies_to_terminal_log_reward_once_per_extra_node():
    import math
    import pytest
    from .per_equation import penalized_targets
    from .gnn import DEST, run_folder
    base=[math.log(.4)]*3
    assert penalized_targets(base,[1,2,4],1.) == base
    target = penalized_targets(base,[1,2,4],.5)
    assert [math.exp(v) for v in target] == pytest.approx([.4,.2,.05])
    assert run_folder(1.) == DEST and run_folder(.5) != run_folder(.1)
    with pytest.raises(ValueError):
        run_folder(0.)


def test_gnn_accepts_only_schema_sources_and_constructed_nodes():
    import pytest
    from lab4_core.network.graph import Graph, NODE_START, WEIGHT_START
    x = INPUTS.index('x')
    zero, one = len(INPUTS), len(INPUTS) + 1
    policy = GraphPolicy()
    state = GraphState(SCHEMA, 22, allow_literals=policy.allow_literals)
    assert set(state.keys) == {x, INPUTS.index('y'), WEIGHT_START, WEIGHT_START + 1}
    for literal in (zero, one):
        with pytest.raises(ValueError, match='operand is unavailable'):
            policy.sample(SCHEMA, replay=Graph((('SUB', literal, literal),), (NODE_START,)))
    graph = Graph((('SUB', x, x), ('SCALE', NODE_START, WEIGHT_START)), (NODE_START+1,))
    assert policy.sample(SCHEMA, replay=graph)[0] == graph
