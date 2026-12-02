"""Conservative deletion audit adapted from lab 2 to one observed RHS channel."""
import numpy as np
from .collection import WIDTH
from .forecast import estimate


def rows(rng, n, length):
    # A moving block stays inside a single independently generated section.
    count = (n+length-1)//length
    start = WIDTH*rng.integers(n//WIDTH, size=count) + rng.integers(WIDTH-length+1, size=count)
    return (start[:, None] + np.arange(length)).ravel()[:n]


def deletion_audit(case, repetitions=128):
    x, y = case.fit
    xg, yg = case.guard
    residual = y-x@estimate(x, y)
    residual -= residual.mean()
    scale = np.sqrt(np.mean(residual**2))
    rng = np.random.default_rng(case.seed+6000000)
    audit = []
    for length in (4, 8, 12):
        base, shifted, delta = [], [], []
        for _ in range(repetitions):
            i = rows(rng, len(y), length)
            j = rows(rng, len(yg), length)
            noise = residual[rows(rng, len(y), length)]
            xx = x[i]
            gram_inverse = np.linalg.pinv(xx.T@xx, hermitian=True)
            operator = gram_inverse@xx.T
            w = operator@y[i]
            base.append(w)
            shifted.append(operator@(y[i]+noise))
            # Each column is the exact OLS refit with its own coefficient fixed at 0.
            restricted = w[:, None]-gram_inverse*(w/gram_inverse.diagonal())[None, :]
            full_rmse = np.sqrt(np.mean((xg[j]@w-yg[j])**2))
            small_rmse = np.sqrt(np.mean((xg[j]@restricted-yg[j,None])**2, axis=0))
            delta.append((small_rmse-full_rmse)/scale)
        lo, hi = np.quantile(base, [.025,.975], axis=0)
        # Exact empirical 1D W1 for two equally sized samples.
        distance = np.mean(abs(np.sort(base,axis=0)-np.sort(shifted,axis=0)),axis=0)
        ratio = distance/np.maximum(np.std(base,axis=0,ddof=1), 1.e-12)
        upper = np.quantile(delta, .95, axis=0)
        audit.append(dict(length=length, ci_low=lo, ci_high=hi, upper=upper, w1_sd=ratio,
                          removable=(lo<=0)&(hi>=0)&(upper<=.25)&(ratio<=1)))
    return np.logical_and.reduce([item['removable'] for item in audit]), audit
