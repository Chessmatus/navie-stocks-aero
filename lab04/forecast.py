"""A conditional neural ODE for edge logits, with a fixed-grid Euler solver."""
import numpy as np
from scipy.special import expit


def estimate(x, y, mask=None, previous=None):
    """OLS update from the surviving coefficients. New coefficients start at zero."""
    mask = np.ones(x.shape[1], bool) if mask is None else mask
    w = np.zeros(x.shape[1])
    if mask.any():
        if previous is not None:
            w[mask] = previous[mask]
        w[mask] += np.linalg.lstsq(x[:, mask], y - x@w, rcond=None)[0]
    return w


def describe(x, y):
    w = estimate(x, y)
    xn = np.sqrt(np.mean(x*x, axis=0))
    yn = np.sqrt(np.mean(y*y))
    marginal = np.abs(x.T@y)/(len(y)*xn*yn)
    contribution = abs(w)*xn/yn
    return np.stack((np.log1p(20*contribution), marginal), axis=-1), w


def initialize(seed=41):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, .35, (4, 8)), np.zeros(8), rng.normal(0, .35, 8), np.zeros(1)]


def integrate(params, features, steps=8):
    a, b, v, d = params
    z = np.full(features.shape[:-1], 1.5)
    path, tape = [z], []
    for k in range(steps):
        inp = np.concatenate((features, z[..., None]/5,
                              np.full_like(z[..., None], k/steps)), axis=-1)
        h = np.tanh(inp@a+b)
        z = z + (h@v+d[0])/steps
        tape.append((inp, h))
        path.append(z)
    return np.stack(path), tape


def backward(params, tape, dz):
    a, _, v, _ = params
    grad = [np.zeros_like(p) for p in params]
    for inp, h in reversed(tape):
        flow_grad = dz/len(tape)
        dh = flow_grad[..., None]*v*(1-h*h)
        grad[0] += inp.reshape(-1, 4).T @ dh.reshape(-1, len(v))
        grad[1] += dh.sum(axis=(0, 1))
        grad[2] += (flow_grad[..., None]*h).sum(axis=(0, 1))
        grad[3] += flow_grad.sum()
        dz = dz + (dh@a[2])/5
    return grad


def training_arrays(cases):
    features, probes, targets, masks = [], [], [], []
    for case in cases:
        x, y = case.fit
        # An independently corrupted view of exactly the same observations.
        rng = np.random.default_rng(case.seed+5000000)
        residual = y-x@estimate(x, y)
        y_changed = y+rng.normal(0, residual.std(), len(y))
        views = [describe(x, target) for target in (y, y_changed)]
        features.append([item[0] for item in views])
        xg, yg = case.guard
        scale = np.sqrt(np.mean(yg**2))
        probes.append(xg*views[0][1]/scale)
        targets.append(yg/scale)
        masks.append(case.truth != 0)
    return tuple(map(np.array, (features, probes, targets, masks)))


def objective(params, batch):
    features, probes, targets, mask = batch
    z, tape = integrate(params, features[:, 0])
    zi, ti = integrate(params, features[:, 1])
    p, pi = expit(z[-1]), expit(zi[-1])
    residual = np.einsum('brj,bj->br', probes, p)-targets
    bce = np.mean(np.logaddexp(0., z[-1])-mask*z[-1])
    loss = bce + .5*np.mean(residual**2) + .015*p.mean() + .5*np.mean((p-pi)**2)
    dp = np.einsum('br,brj->bj', residual, probes)/residual.size
    dp += (.015+p-pi)/p.size
    dz = (p-mask)/p.size + dp*p*(1-p)
    gi = backward(params, ti, (pi-p)*pi*(1-pi)/p.size)
    grad = [g+h for g, h in zip(backward(params, tape, dz), gi)]
    return float(loss), grad


def train(cases, epochs=110):
    arrays = training_arrays(cases)
    params = initialize()
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    rng = np.random.default_rng(42)
    history, step = [], 0
    for epoch in range(epochs):
        losses = []
        for idx in np.array_split(rng.permutation(len(cases)), 8):
            loss, grad = objective(params, [arr[idx] for arr in arrays])
            step += 1
            for j, g in enumerate(grad):
                m[j] = .9*m[j] + .1*g
                v[j] = .999*v[j] + .001*g*g
                params[j] -= .015*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1.e-8)
            losses.append(loss)
        history.append(np.mean(losses))
    return params, history
