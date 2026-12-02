import numpy as np
from .collection import make_case, TERMS
from .forecast import estimate, initialize, objective, training_arrays
from .run import adjacency, harmonic_response
from .pruning import rows


def test_discrete_ode_gradient():
    batch = training_arrays([make_case(5, 33),make_case(11, 34)])
    params = initialize()
    _, grads = objective(params, batch)
    rng = np.random.default_rng(31)
    direction = [rng.normal(size=p.shape) for p in params]
    eps = 1.e-6
    plus = objective([p+eps*d for p,d in zip(params,direction)],batch)[0]
    minus = objective([p-eps*d for p,d in zip(params,direction)],batch)[0]
    np.testing.assert_allclose((plus-minus)/(2*eps),sum(np.sum(g*d) for g,d in zip(grads,direction)),rtol=1.e-6)


def test_refit_and_dag():
    c = make_case(5, 541)
    x,y = c.fit
    w = estimate(x,y)
    g = np.linalg.inv(x.T@x)
    for j in range(len(TERMS)):
        mask = np.arange(len(TERMS)) != j
        reduced = estimate(x,y,mask,w)
        np.testing.assert_allclose(reduced,w-g[:,j]*w[j]/g[j,j],atol=1.e-10)
    a = adjacency(c.truth!=0)
    assert np.array_equal(a[:len(TERMS),-1], c.truth!=0)
    assert not np.tril(a).any()


def test_blocks_and_response():
    i = rows(np.random.default_rng(44),320,8).reshape(-1,8)
    assert np.all(i[:,0]//32==i[:,-1]//32) and np.all(np.diff(i,axis=1)==1)
    w = np.array([-.5,-1.,.75])
    np.testing.assert_allclose(harmonic_response(w,np.array([1.])),[1.5])
