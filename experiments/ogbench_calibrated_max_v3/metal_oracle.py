"""Reuse the verified full-support Metal search; do not reevaluate JAX here."""
import time
import numpy as np
from experiments.ogbench_calibrated_max_v2.metal_oracle import MetalOracle as PreviousOracle


class MetalOracle(PreviousOracle):
    def candidates(self, agent):
        start = time.perf_counter()
        def convert(tree):
            if isinstance(tree, dict):
                return {key: convert(value) for key, value in tree.items()}
            return np.asarray(tree)
        self.send(dict(params=convert(agent.network.params["modules_value"]), return_full=False))
        result = self.receive()
        if result["request_sha256"] != self.request_sha256:
            raise RuntimeError("stale Metal response")
        if result["scanned_valid_edges"] != len(self.valid):
            raise RuntimeError("incomplete Metal search")
        indices = np.asarray(result["indices"], np.int64)
        positions = np.searchsorted(self.valid, indices)
        if (len(indices) != 256 or len(np.unique(indices)) != 256 or
            np.any(positions >= len(self.valid)) or
            not np.array_equal(self.valid[positions], indices) or
            not np.isfinite(result["distances"]).all()):
            raise RuntimeError("invalid Metal candidate edges or values")
        result["total_seconds"] = time.perf_counter() - start
        return indices, result
