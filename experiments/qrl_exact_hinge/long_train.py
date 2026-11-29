"""Use the same development screen, freeze rule and held-out seeds as Scheme A."""
import argparse
from pathlib import Path

from experiments.suite_feasible_normalization.run import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    root = parser.parse_args().root.resolve()
    run(root, method="exact_hinge", protocol=Path(__file__).with_name("long_protocol.md"),
        fixed_config=dict(gamma=1., rho=0.))
