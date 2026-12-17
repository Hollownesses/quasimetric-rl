"""Robustness check after the first long-graph fit. No seed-based selection."""
from .graphs import fit, torch

if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for seed in (2004,2005):
        for mode in ("ar","fixed"):
            print("additional paired initialization",seed,mode,flush=True)
            fit("long",mode,seed=seed)

