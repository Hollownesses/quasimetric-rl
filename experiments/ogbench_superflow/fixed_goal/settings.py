"""Single fixed-goal repeat; all choices frozen before inspecting its results."""
from pathlib import Path
from experiments.ogbench_superflow.settings import CONFIG as PREVIOUS, DEFAULT_RAW, ROOT

HERE = Path(__file__).resolve().parent
OLD = ROOT/'results/ogbench_superflow_20261115'
CONFIG = {**PREVIOUS, 'native_weight': 0., 'probe_weight': 0.,
          'shared_source_weight': .55, 'background_weight': .45,
          'continuation_horizon': 256, 'probe_exclusion_tolerance': 1e-6,
          'flow_scan_batch': 8192, 'balance_tolerance': 1e-10,
          'source_deficit_limit': .05, 'total_deficit_limit': .05,
          'minimum_absorption': .95, 'minimum_successes': 18}
TRAIN_REL = 'experiments/ogbench_official_qrl/data/pointmaze-medium-navigate-v0.npz'
