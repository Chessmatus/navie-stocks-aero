"""Evaluate real-domain prefix expressions and fit per-occurrence constants with BFGS."""
from collections import Counter
import warnings

import numpy as np
from scipy.optimize import minimize

from .tree import OPS

FUNCTIONS = dict(zip(OPS,(np.add,np.subtract,np.multiply,np.divide,np.sqrt,np.log,
                          np.exp,np.sin,np.cos,np.square)))
BINARY = set(OPS[:4])


def evaluate(tokens, x, variables, constants):
    stack = []
    j = len(constants)
    with np.errstate(all='ignore'):
        for op in reversed(tokens):
            if op == 'C':
                j -= 1
                stack.append(constants[j])
            elif op in variables:
                stack.append(x[:,variables.index(op)])
            else:
                left = stack.pop()
                val = FUNCTIONS[op](left,stack.pop()) if op in BINARY else FUNCTIONS[op](left)
                if not np.isfinite(val).all():
                    return None
                stack.append(val)
    return stack[0]


def mse(tokens, x, y, variables, constants):
    pred = evaluate(tokens,x,variables,constants)
    if pred is not None:
        with np.errstate(all='ignore'):
            value = np.mean((y-pred)**2)
        if np.isfinite(value):
            return float(value)
    return None


class Fitter:
    def __init__(self, x,y,variables,seed):
        self.x,self.y,self.variables = x,y,variables
        self.rng = np.random.default_rng(seed)
        self.cache = {}
        self.visits = Counter()

    def fit(self, tokens):
        self.visits[tokens] += 1
        n = tokens.count('C')
        old = self.cache.get(tokens)
        if old is not None and (not n or self.visits[tokens]%32):
            return old
        start = np.ones(n) if old is None else self.rng.normal(size=n)
        def loss(params):
            err = mse(tokens,self.x,self.y,self.variables,params)
            return 1.e30 if err is None else err
        params = start
        if n:
            if loss(start)>=1.e30:
                for _ in range(3):
                    start=self.rng.uniform(-2,2,size=n)
                    if loss(start)<1.e30:
                        break
            with warnings.catch_warnings(), np.errstate(all='ignore'):
                warnings.simplefilter('ignore', RuntimeWarning)
                opt = minimize(loss,start,method='BFGS',options={'maxiter':50,'gtol':1.e-7})
            params = opt.x if loss(opt.x)<=loss(start) else start
        error = mse(tokens,self.x,self.y,self.variables,params)
        candidate = (error,params.tolist())
        if old is not None and old[0] is not None and (error is None or old[0]<error):
            candidate = old
        self.cache[tokens] = candidate
        return candidate


def formula(tokens, constants):
    stack=[]
    j=len(constants)
    for token in reversed(tokens):
        if token in BINARY:
            left,right=stack.pop(),stack.pop()
            stack.append(f'({left} {token} {right})')
        elif token=='square':
            stack.append(f'({stack.pop()})²')
        elif token in OPS:
            stack.append(f'{token}({stack.pop()})')
        elif token=='C':
            j-=1
            stack.append(f'{constants[j]:.7g}')
        else:
            stack.append(token)
    return stack[0]
