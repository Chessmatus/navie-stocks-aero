"""Scalar observable equations derived from the measurements used in labs 1 and 2."""
import numpy as np
from ..protocol import ROOT

NAMES = ('wake', 'attenuation', 'phase')
REFERENCES = {
    'square': '* square x C', 'square_y': '+ * square x C * y C',
    'square_difference_log': '+ * square - x y C * log + y 1 C',
    'rational_sum': '* / + x y + square x 1 C', 'product': '* x y',
    'square_difference': '* square - x y C',
    't05_spring_measurement': '+ * Q C * V C',
    't09_pendulum_measurement': '+ * sin Q C * V C',
    'wake': '* + A B C', 'attenuation': '+ * sqrt U C * U C',
    'phase': '+ * sqrt U C * U C',
}

def load(index):
    name = NAMES[index]
    labels = ('train','validation','test')
    if name == 'wake':
        with np.load(ROOT/'data/turbine_1L/measurement_crop.npz') as archive:
            field = archive['velocity']
            # Central differences on interior nodes; sample identical locations in each frame.
            gradients = [np.gradient(field[...,j], archive[axis], axis=j+1)
                         [:,2:-2:5,2:-2:5,2:-2:5].reshape(len(field),-1)
                         for j,axis in enumerate('xyz')]
        blocks = (slice(0,10),slice(10,14),slice(14,18))
        raw = {s:(np.column_stack([g[b].ravel() for g in gradients[:2]]),
                  gradients[2][b].ravel()) for s,b in zip(labels,blocks)}
        variables = ('A','B')
        description = 'Несжимаемость следа ротора: производная третьей компоненты скорости'
        xs = np.full(2, np.sqrt(np.mean(raw['train'][1]**2)))
        predict = lambda x: -x.sum(axis=1)
        reference = 'w_z = -(u_x + v_y)'
    else:
        variables = ('U',)
        description = 'СВЧ-линия: '+('затухание' if name=='attenuation' else 'фазовый коэффициент')
        raw = {}
        with np.load(ROOT/'lab02/data/propagation_measured.npz') as a:
            for split,device in zip(labels,('ZNA','ENA','VectorStar')):
                gamma = a[device+'_gamma']
                raw[split] = ((a[device+'_frequency_hz']/1e10)[:,None],
                              gamma.real if name=='attenuation' else gamma.imag)
        xs = np.ones(1)
        def design(x):
            return np.column_stack((np.sqrt(x[:,0]),x[:,0]))
        coefs = np.linalg.lstsq(design(raw['train'][0]),raw['train'][1],rcond=None)[0]
        predict = lambda x: design(x) @ coefs
        reference = 'a sqrt(U) + b U'
    ys = float(np.sqrt(np.mean(raw['train'][1]**2)))
    splits = {s:(x/xs,y/ys) for s,(x,y) in raw.items()}
    x,y = raw['test']
    ref = dict(formula=reference,test_mse=float(np.mean((y-predict(x))**2)),
               weights=([-1.,-1.] if name=='wake' else coefs.tolist()))
    return dict(name=name,description=description,inputs=variables,zero_columns=[],
                frames=None,compact=(splits,xs,ys),new_reference=ref)
