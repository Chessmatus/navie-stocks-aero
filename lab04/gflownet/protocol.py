"""Shared fixed protocol and verification of the upstream implementation."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = Path(os.environ.get("LAB4_UPSTREAM", ROOT/"tmp/lab04_gfn/student")).resolve()
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/"tmp/lab04_gfn/mpl"))
PIN = "99df0241b1ead958fddc1383a8747fe9ac6e2c07"
for name, digest in json.loads((HERE/"upstream_blobs.json").read_text()).items():
    path = UPSTREAM/name
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Set LAB4_UPSTREAM to checkout {PIN}.")
    data = path.read_bytes()
    if hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()!=digest:
        raise ValueError(f"Unexpected upstream file: {name}")
sys.path.insert(0, str(UPSTREAM))
from data.loader import load_cases
from data.synthetic import synthetic_collection
from lab4_core.config import Config
from lab4_core.losses.rl.graph_loss import Evaluator
from lab4_core.network.unet_gru import UNetGRU

SEED = 17
ROUNDS = 15
BATCH = 2
DRAWS = 4
TEST_DRAWS = 32
TEMPERATURE = .1
RESULTS = HERE/"results"
CFG = Config(seed=SEED, candidates=DRAWS)


def cases():
    training, heldout = synthetic_collection()
    return load_cases(UPSTREAM/"data/prepared") + training, heldout


def evaluator(case, edge_weight=None):
    weights = CFG.weights
    if edge_weight is not None:
        if not np.isfinite(edge_weight) or edge_weight < 0:
            raise ValueError('edge_weight must be finite and nonnegative')
        accuracy, _, kl, distance = weights
        weights = (accuracy, edge_weight, kl, distance)
    return Evaluator(case, weights, CFG.kl_rows, CFG.invalid_penalty)


def batches(n, rounds=ROUNDS):
    rng = np.random.default_rng(SEED+1)
    for _ in range(rounds):
        order = rng.permutation(n)
        for i in range(0,n,BATCH):
            yield order[i:i+BATCH]


def rl_model():
    return UNetGRU(CFG.max_ops, CFG.unet_width, CFG.hidden,
                   graph_unet_width=CFG.graph_unet_width, data_encoder=CFG.data_encoder,
                   context_rows=CFG.context_rows, table_layers=CFG.table_layers)
