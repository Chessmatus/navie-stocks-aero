import torch
from .per_equation import IndividualPolicy, schema_for
from .policy import FlowPolicy
from .protocol import CFG, SEED, cases
from lab4_core.network.graph import Graph, INPUTS, NODE_START


def test_same_generator_and_probabilities_as_zero_context_reference():
    schema = schema_for(cases()[1][0])
    torch.manual_seed(SEED)
    ref = FlowPolicy()
    torch.manual_seed(SEED)
    individual = IndividualPolicy()
    assert IndividualPolicy.draw is FlowPolicy.draw
    assert not hasattr(individual,'encoder') and individual.log_z.ndim==0
    with torch.no_grad():
        for seed in range(6):
            torch.manual_seed(seed)
            ref_trace, trace = [], []
            g1,p1,b1,t1 = ref.draw(individual.context_zero,schema,stop_trace=ref_trace)
            torch.manual_seed(seed)
            g2,p2,b2,t2 = individual.sample(schema,stop_trace=trace)
            assert (g1,b1,t1,ref_trace)==(g2,b2,t2,trace)
            torch.testing.assert_close(p1,p2,rtol=0,atol=0)
            assert not trace[0]['allowed'] and len(g2.nodes)<=CFG.max_ops


def test_complete_arguments_and_original_stop_mask():
    x,y = (INPUTS.index(n) for n in ('x','y'))
    i = NODE_START
    graph = Graph((('SQUARE',x,-1),('SIN',y,-1),('SUB',i,i+1)),(i+2,))
    policy=IndividualPolicy()
    trace=[]
    with torch.no_grad():
        g,_,_,_=policy.sample(dict(inputs=('x','y'),outputs=('f',),parameter_names=('a','b')),
                              replay=graph,stop_trace=trace)
    assert g==graph
    assert [s['allowed'] for s in trace] == [False,True,False,True]
    assert [s['action'] for s in trace] == ['SQUARE','SIN','SUB','STOP']
