"""New runs live apart from the frozen models. No evaluation input here."""
import json, os
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import optax
from experiments.path_regret.train import ROOT,TRAIN,sha,write,load,save,Encoder,distance
from experiments.path_regret.tail import Independent
from experiments.qrl_projected.models import base,directory,batch,critic,correction,PRE
OUT=Path(os.environ.get('GEOMETRY_FLOW_OUT',ROOT/'results/qrl_geometry_flow_20261213'))
OLD=ROOT/'results/qrl_projected_20261213'
DIAG=ROOT/'results/tail_diagnosis_20261213'
def folder(i):return OUT/f'seed{i}'
def read(path):return json.loads(path.read_text())
