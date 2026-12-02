"""Reproduce the full numerical experiment from the repository root."""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit
from .collection import FAMILIES, TERMS, collection
from .forecast import describe, estimate, integrate, train
from .pruning import deletion_audit

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/'results'


def relative(y, pred):
    return float(np.linalg.norm(y-pred)/np.linalg.norm(y))


def metrics(truth, predicted):
    tp = np.count_nonzero(truth & predicted)
    fp = np.count_nonzero(~truth & predicted)
    fn = np.count_nonzero(truth & ~predicted)
    return dict(exact=float(np.all(truth==predicted,axis=1).mean()),
                f1=float(2*tp/(2*tp+fp+fn)), fp=int(fp), fn=int(fn))


def predict_case(params, case):
    x, y = case.fit
    features, _ = describe(x, y)
    path = integrate(params, features)[0]
    neural = path[-1]>=0
    removable, audit = deletion_audit(case)
    final = neural | ~removable
    masks = np.vstack((path>=0, final))
    previous = None
    fits = []
    for mask in masks:
        previous = estimate(x, y, mask, previous)
        fits.append(previous)
    baseline = features[:,0] > np.log1p(20*.05)
    xt, yt = case.test
    result = {}
    for name, mask in [('baseline',baseline), ('ode',neural), ('guarded',final)]:
        w = estimate(x, y, mask)
        result[name] = dict(mask=mask, w=w, error=relative(yt,xt@w))
    result.update(family=case.family, seed=case.seed, truth=case.truth)
    return result, dict(logits=path, path_masks=masks, path_w=np.array(fits),
                        audit=audit, x=xt, y=yt, features=features)


def oscillator(w, t):
    # RLC current q and charge r. Spatial jets vanish in a lumped circuit.
    def rhs(time, state):
        q, r = state
        voltage = np.cos(1.7*time)+.45*np.sin(.6*time)
        return w[0]*q+w[1]*r+w[2]*voltage, q
    return solve_ivp(rhs, (t[0],t[-1]), (.3,-.25), t_eval=t,
                     rtol=1e-10, atol=1e-12).y[0]


def harmonic_response(w, omega):
    """Velocity/force or current/voltage for r'=q and q'=w0 q + w1 r + w2 s."""
    return w[2]*(1j*omega)/(-omega**2 - 1j*w[0]*omega - w[1])


def adjacency(masks):
    # Fixed order of operator nodes, then the RHS root. A[source, target] = 1.
    n = masks.shape[-1]
    result = np.zeros((*masks.shape[:-1], n+1, n+1), dtype=np.uint8)
    result[..., :n, n] = masks
    return result


def serial(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj))


def run():
    RESULTS.mkdir(exist_ok=True)
    training = collection(1,8)
    params, history = train(training)
    np.savez(RESULTS/'network.npz', **dict(zip(('a','b','v','d'),params)), loss=history)
    cases = collection(2,3)
    # Store whole realizations, including disjoint fitting, audit and scoring probes.
    all_cases = training + cases
    data_dir = ROOT/'data'
    data_dir.mkdir(exist_ok=True)
    arrays = {}
    for split_name in ('fit', 'guard', 'test'):
        pairs = [getattr(c, split_name) for c in all_cases]
        arrays[split_name+'_X'] = np.stack([x for x,y in pairs])
        arrays[split_name+'_y'] = np.stack([y for x,y in pairs])
    np.savez_compressed(data_dir/'collection.npz', **arrays,
                        terms=TERMS, family_names=[f[1] for f in FAMILIES],
                        family=[c.family for c in all_cases], seed=[c.seed for c in all_cases],
                        split=['train']*len(training)+['test']*len(cases),
                        truth=np.stack([c.truth for c in all_cases]))
    records, frequency_rows = [], []
    omega = np.geomspace(.1,10,101)
    for case in cases:
        row, details = predict_case(params, case)
        records.append(row)
        if case.family in (4,5):
            ref = harmonic_response(case.truth, omega)
            approx = harmonic_response(row['guarded']['w'], omega)
            frequency_rows.append(dict(seed=case.seed, family=case.family,
                                       relative_error=relative(ref, approx)))
        if case.family==5 and case.seed%100==0:
            t = np.linspace(0,12,241)
            traj = oscillator(case.truth,t)
            fitted = oscillator(row['guarded']['w'],t)
            example = dict(case_seed=case.seed, trajectory_error=relative(traj,fitted),
                           shape_error=relative(case.test[1],case.test[0]@row['guarded']['w']),
                           integration_gap=float(np.max(abs(expit(details['logits'][-1])-
                                 expit(integrate(params,details['features'],steps=32)[0][-1])))))
            (RESULTS/'example_audit.json').write_text(json.dumps(details.pop('audit'),default=serial,indent=2))
            np.savez_compressed(RESULTS/'example.npz', **details, truth=case.truth,
                                prediction=case.test[0]@row['guarded']['w'], t=t,
                                trajectory=traj, trajectory_fit=fitted, omega=omega,
                                response=ref, response_fit=approx,
                                adjacency=adjacency(details['path_masks']))
    truth = np.array([row['truth']!=0 for row in records])
    summary = {}
    for name in ('baseline','ode','guarded'):
        predicted = np.array([row[name]['mask'] for row in records])
        errors = [row[name]['error'] for row in records]
        summary[name] = dict(**metrics(truth,predicted), correct=int(np.all(truth==predicted,axis=1).sum()),
                             median_error=float(np.median(errors)), max_error=float(max(errors)))
    report = dict(train=len(training), test=len(cases), n_terms=len(TERMS),
                  distinct_masks=len(set(tuple(case.truth!=0) for case in training)),
                  summary=summary, example=example, harmonic_checks=frequency_rows, records=records)
    (RESULTS/'report.json').write_text(json.dumps(report,default=serial,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2))
    return report


if __name__=='__main__':
    run()
