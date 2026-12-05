import copy
import itertools
import numpy as np
from .policy import GraphState
from .protocol import cases
from lab4_core.network.graph import INPUTS


def small_case():
    return dict(inputs=('x','y'),outputs=('f',),parameter_names=('a','b'))


def test_uniform_backward_over_distinct_parents():
    x,y=map(INPUTS.index,('x','y'))
    terminal=[]
    probabilities=[]
    for order in itertools.permutations(('ADD','SUB')):
        s=GraphState(small_case(),3)
        leaves={}
        prob=1.
        for op in order:
            leaves[op]=s.add(op,x,y)
            prob/=len(s.sinks)
        assert s.legal()['MUL'].any()
        root=s.add('MUL',leaves['ADD'],leaves['SUB'])
        prob/=len(s.sinks)
        terminal.append((s.keys,s.as_graph([root]).signature_edges()))
        probabilities.append(prob)
    assert terminal[0]==terminal[1]
    assert probabilities==[.5,.5]


def test_every_transition_can_finish_and_reverse_on_tiny_grammar():
    # Exhaustively enumerate all states of two operators at depth <= 3.
    from collections import defaultdict
    parents=defaultdict(set)
    frontier=[GraphState(small_case(),3)]
    for depth in range(3):
        following={}
        for state in frontier:
            for op,mask in state.legal().items():
                if op not in ('ADD','NEG'):
                    continue
                for i,j in zip(*np.nonzero(mask)):
                    child=copy.deepcopy(state)
                    child.add(op,state.keys[i],state.keys[j] if op=='ADD' else -1)
                    key=frozenset(child.nodes)
                    parents[key].add(frozenset(state.nodes))
                    following[key]=child
        for key,child in following.items():
            assert len(parents[key])==len(child.sinks)
            if depth==2:
                assert len(child.sinks)==1
        frontier=list(following.values())


def test_split_and_selection_without_targets():
    from .compare import without_answers
    train,test=cases()
    assert len(train)==28 and len(test)==6
    assert set(c['name'] for c in train).isdisjoint(c['name'] for c in test)
    for case in test:
        visible=without_answers(case)
        assert 'reference' not in visible and 'test' not in visible['splits']
        assert [len(case['splits'][s][0]) for s in ('train','validation','test')]==[192,128,128]


def test_replay_reproduces_probabilities_without_sampling():
    import torch
    from .policy import FlowPolicy
    torch.manual_seed(32)
    model = FlowPolicy(width=8,limit=5)
    context = torch.zeros(8)
    case = dict(inputs=('x','y'),outputs=('f','g'),parameter_names=('a','b'))
    with torch.no_grad():
        graph, forward, backward, path = model.draw(context,case)
        rng_state = torch.get_rng_state()
        replayed, other_forward, other_backward, other_path = model.draw(context,case,replay=graph)
        assert torch.equal(torch.get_rng_state(),rng_state)
        assert replayed == graph and path == other_path and backward == other_backward
        torch.testing.assert_close(forward,other_forward)


def test_canonical_teacher_paths_and_entropy_counts():
    from .hybrid import teacher_graph
    from .policy import FlowPolicy
    from lab4_core.network.graph import graph_distance
    import torch
    model = FlowPolicy(width=8)
    with torch.no_grad():
        for case in cases()[0]:
            teacher, tokens = teacher_graph(case)
            entropies = []
            drawn, forward, _, _ = model.draw(torch.zeros(8), case, replay=teacher, entropies=entropies)
            assert teacher == drawn and graph_distance(drawn, case['reference']) == 0.
            assert tokens == len(entropies)
            assert torch.isfinite(forward) and torch.isfinite(torch.stack(entropies)).all()


def test_terminal_reward_baseline():
    import math
    from .terminal_reward import AdaptiveBaseline, FLOOR
    baseline = AdaptiveBaseline()
    assert baseline.log_rewards([0.] * 4) == [math.log(FLOOR)] * 4
    assert baseline.value is None
    raw = np.array([0., .25, .75, 1.])
    # The initial batch mean is .5; Eq. 5 is applied to all candidates at that baseline.
    expected = np.maximum(FLOOR, raw*(.1 + .9*raw/.5))
    np.testing.assert_allclose(np.exp(baseline.log_rewards(raw)), expected)
    snapshot = baseline.value
    log_rewards = baseline.log_rewards([.25, 1., .25, 1.])
    assert log_rewards[0] == log_rewards[2]
    assert math.isclose(math.exp(log_rewards[0]), .25*(.1 + .9*.25/snapshot))


def test_sample_gallery_groups_identical_terminal_graphs():
    from .terminal_report import structure_key
    from lab4_core.network.graph import Graph, INPUTS, NODE_START
    x, y = (INPUTS.index(v) for v in ('x', 'y'))
    i = NODE_START
    add_then_neg = Graph((('ADD', x, y), ('NEG', x, -1), ('SUB', i, i+1)), (i+2,))
    neg_then_add = Graph((('NEG', x, -1), ('ADD', y, x), ('SUB', i+1, i)), (i+2,))
    reversed_sub = Graph(neg_then_add.nodes[:2]+(('SUB', i, i+1),), (i+2,))
    with_identity = Graph(add_then_neg.nodes+(('ID', i+2, -1),), (i+3,))
    assert structure_key(add_then_neg) == structure_key(neg_then_add)
    assert structure_key(add_then_neg) != structure_key(reversed_sub)
    assert structure_key(add_then_neg) != structure_key(with_identity)
