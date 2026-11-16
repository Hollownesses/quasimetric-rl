"""Frozen single-run neural feasibility configuration."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEFAULT_RAW = Path('/Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements')
FROZEN_PROBE = ROOT/'results/query_mix_risk_20261106/frozen.json'
THEORY_COMMIT = 'd67259c6f6ffc4fcdef252800a72d153a7b4bdd5'
ENV = 'pointmaze-medium-navigate-v0'
CONFIG = dict(steps=512, batch=256, sampling_seed=2001, network_seed=2001,
              lr=3e-4, risk_weight=1., rho=1000., hidden_dims=[128,128],
              flow_initial=1., dual_initial=1., goal_radius=1.,
              native_weight=.5, probe_weight=.05, background_weight=.45,
              validation_seed=9001, validation_size=8192, scan_batch=256,
              test_cell_width=4., probe_horizon=256, official_horizon=1000,
              official_seed=0, official_episodes_per_task=5,
              ranking_tolerance=.001, seconds_limit=1800)
