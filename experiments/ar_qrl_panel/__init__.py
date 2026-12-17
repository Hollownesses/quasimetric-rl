"""Paired panel-calibrated AR-QRL. Keep prior experiment directories read-only."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(os.environ.get("AR_PANEL_OUT",ROOT/"results/ar_qrl_panel_20261214")).resolve()
OLD = ROOT/"results/ar_qrl_20261213"
if OUT==OLD or OLD in OUT.parents:
    raise ValueError("Use a fresh experiment directory")
os.environ["AR_QRL_OUT"] = str(OUT)
os.environ.setdefault("MPLCONFIGDIR",str(OUT/"mplcache"))

