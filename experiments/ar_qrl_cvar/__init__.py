"""Run in a dedicated process. New experiments may only write to the new output root."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PANEL = ROOT/"results/ar_qrl_panel_20261214"
QRL = ROOT/"results/qrl_power_repair_20261213/qrl"
OUT = ROOT/"results/ar_qrl_cvar_20261214"
os.environ["AR_PANEL_OUT"] = os.environ["AR_QRL_OUT"] = str(OUT)
os.environ["MPLCONFIGDIR"] = str(OUT/"mplcache")
