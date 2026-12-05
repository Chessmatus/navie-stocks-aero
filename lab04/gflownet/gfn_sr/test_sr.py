import numpy as np
import torch
from .tree import Grammar, Policy
from .fit import evaluate, Fitter


def test_preorder_slots_masks_and_forward_probability():
    torch.manual_seed(14)
    g=Grammar(('x','y'),max_depth=3)
    policy=Policy(g,width=12)
    draws,trace=policy.draw(96)
    context,mask,actions,alive=trace
    with torch.no_grad():
        full=policy.log_forward(trace)
        state=None
        direct=torch.zeros(len(draws))
        for t in range(context.shape[1]):
            logits,state=policy.logits(context[:,t:t+1],state)
            lp=logits[:,0].masked_fill(~mask[:,t],-torch.inf).log_softmax(-1)
            direct+=lp.gather(1,actions[:,t:t+1])[:,0]*alive[:,t]
        torch.testing.assert_close(full,direct)
    for i,prefix in enumerate(draws):
        assert len(prefix)==alive[i].sum()
        def check(index,parent,depth,sibling=None,trig=False):
            token=prefix[index]
            src=[g.tokens.index(t) if t is not None else g.blank for t in (parent,sibling)]
            assert context[i,index].tolist()==src
            if depth==3:
                assert token in ('x','y','C')
            if parent is not None and token=='C':
                assert sibling is not None
            if trig:
                assert token not in ('sin','cos')
            next_index=index+1
            arity=g.arity[g.tokens.index(token)]
            if arity:
                first=prefix[next_index]
                nested=trig or token in ('sin','cos')
                next_index=check(next_index,token,depth+1,trig=nested)
                if arity==2:
                    next_index=check(next_index,token,depth+1,first,nested)
            return next_index
        assert check(0,None,0)==len(prefix)
    policy.log_forward(trace).mean().backward()
    assert policy.head.weight.grad.abs().sum()>0


def test_order_domain_and_independent_bfgs_constants():
    x=np.linspace(-1,1,60)[:,None]
    tokens=('+','*','x','C','C')
    y=2.3*x[:,0]-.5
    fitter=Fitter(x,y,('x',),17)
    error,params=fitter.fit(tokens)
    assert error<1.e-12
    np.testing.assert_allclose(params,[2.3,-.5],atol=1.e-6)
    assert evaluate(('log','x'),x,('x',),[]) is None
    assert evaluate(('/','x','-','x','x'),x,('x',),[]) is None


def test_student_j_matches_original_linear_references():
    from .run import datasets, prepare
    from .student_score import REFERENCES, StudentScore
    from ..protocol import evaluator

    tasks = datasets('formulas')
    for index in (0, 1, 4, 5):
        task = tasks[index]
        splits, _, _ = prepare(task)
        variables = task['inputs']
        key = task['name'].removeprefix('synthetic_holdout_')
        tree = tuple(REFERENCES[key].split())
        fit = Fitter(*splits['train'], variables, seed=17).fit(tree)
        actual = StudentScore(task, splits, variables).score(tree, fit)
        expected = evaluator(task).evaluate(task['reference'])
        assert expected['valid'] and actual['distance'] == expected['graph_distance'] == 0
        assert actual['edges'] == expected['edges']
        np.testing.assert_allclose(actual['J'], expected['J'], atol=1e-8, rtol=0)
