"""Student J for prefix trees with independently fitted nonlinear leaf constants."""
import warnings
import numpy as np
from scipy.optimize import least_squares
from ..protocol import CFG
from lab4_core.losses.rl.graph_loss import Fit
from lab4_core.losses.rl.kl import gaussian_kl
from lab4_core.network.graph import INPUTS
from .fit import evaluate, mse, BINARY
from .tree import OPS
from .measurements import REFERENCES


def edges(tokens):
    # Matrix counts a repeated source once per receiving node. Signatures keep both ports.
    seq = iter(tokens)
    coef = 0
    size = 1  # output
    signatures = set()
    def read():
        nonlocal coef, size
        op = next(seq)
        if op == 'C':
            coef += 1
            return ('C',coef), ('C',coef)
        if op not in OPS:
            return (op,), (op,)
        left, left_id = read()
        args = [left]
        ids = [left_id]
        if op in BINARY:
            right, right_id = read()
            args.append(right)
            ids.append(right_id)
        size += len(set(ids))
        if op in ('+','*'):
            args.sort(key=repr)
        sig = (op,*args)
        signatures.update((a,sig,i) for i,a in enumerate(args))
        return sig, object()
    root,_ = read()
    signatures.add((root,('output',),0))
    return size, signatures


def local_fit(tokens,x,y,variables,c,refit):
    def residual(p):
        pred = evaluate(tokens,x,variables,p)
        if pred is None:
            raise ValueError('undefined model')
        return pred-y
    p = np.array(c,dtype=float)
    if refit:
        p = least_squares(residual,p,max_nfev=60).x
    r = residual(p)
    cols = []
    for j in range(len(p)):
        h = np.cbrt(np.finfo(float).eps)*max(1.,abs(p[j]))
        direction = np.zeros_like(p)
        direction[j] = h
        cols.append((residual(p+direction)-residual(p-direction))/(2*h))
    jac = np.column_stack(cols)
    scale = np.maximum(np.linalg.norm(jac,axis=0),1.e-15)
    _,s,vh = np.linalg.svd(jac/scale,full_matrices=False)
    keep = s>1e-8*s[0]
    basis = vh[keep].T
    variance = max(r@r/max(1,len(r)-sum(keep)),1e-12*max(np.mean(y*y),1e-12))
    mat = (basis/s[keep])/scale[:,None]
    return Fit(p,variance*mat@mat.T,np.sum(basis*basis,axis=1)>1-1e-8,tuple(range(len(p))))


class StudentScore:
    def __init__(self,task,splits,variables):
        self.x,self.y = splits['train']
        self.xv,self.yv = splits['validation']
        self.variables = variables
        self.energy = max(np.mean(self.y**2),1e-12)
        self.target = edges(REFERENCES[task['name'].removeprefix('synthetic_holdout_')].split())[1]
        self.cols = [i for i,v in enumerate(task['inputs']) if v in INPUTS and INPUTS.index(v) in task['zero_columns']]
        frames = task['frames']
        self.n = min(CFG.kl_rows,len(self.y))
        if frames is not None:
            self.n = np.searchsorted(frames,frames[self.n-1],side='right')
        self.cache = {}

    def score(self,tokens,fit):
        err,c = fit
        if err is None:
            return None
        key = tokens,tuple(c)
        if key not in self.cache:
            with np.errstate(all='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                try:
                    self.cache[key] = self.calculate(tokens,c)
                except (ValueError,ArithmeticError,np.linalg.LinAlgError):
                    self.cache[key] = None
        return self.cache[key]

    def calculate(self,tokens,c):
        val = mse(tokens,self.xv,self.yv,self.variables,c)
        if val is None:
            return None
        kl = 0.
        if c:
            full = local_fit(tokens,self.x,self.y,self.variables,c,False)
            if not full.identifiable.all():
                return None
            if self.cols:
                x,y = self.x[:self.n],self.y[:self.n]
                orig = full if len(x)==len(self.x) else local_fit(tokens,x,y,self.variables,c,True)
                changed = x.copy()
                changed[:,self.cols] = 0
                kl = gaussian_kl(orig,local_fit(tokens,changed,y,self.variables,c,True))
                if kl is None:
                    return None
        size,actual = edges(tokens)
        d = len(self.target ^ actual)/len(self.target | actual)
        wa,we,wk,wd = CFG.weights
        j = wa*val/self.energy + we*size + wk*kl + wd*d
        if np.isfinite(j) and j<=1e12:
            return dict(J=float(j),NMSE=float(val/self.energy),edges=size,KL=float(kl),distance=d)
