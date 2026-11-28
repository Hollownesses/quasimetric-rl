"""Current full-support Metal search, refined with the original JAX forward."""
import json
import hashlib
import os
import pickle
from pathlib import Path
import struct
import select
import subprocess
import time

import numpy as np
from experiments.ogbench_calibrated_max_v2.oracle import evaluate_edges


class MetalOracle:
    def __init__(self, python, observations, valid, log_path, batch_size=65536, topk=256):
        self.log = Path(log_path).open("x")
        self.process = subprocess.Popen([str(python),"-u",str(Path(__file__).with_name("metal_worker.py"))],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTORCH_ENABLE_MPS_FALLBACK="0"))
        self.observations, self.valid = observations, valid
        self.send(dict(observations=observations,valid=valid,batch_size=batch_size,topk=topk))
        self.metadata = self.receive()
        assert self.metadata["ready"] and self.metadata["device"] == "mps"

    def send(self, obj):
        message=pickle.dumps(obj,protocol=4)
        self.request_sha256=hashlib.sha256(message).hexdigest()
        self.process.stdin.write(struct.pack(">Q",len(message)))
        self.process.stdin.write(message)
        self.process.stdin.flush()

    def receive(self):
        if not select.select([self.process.stdout],[],[],120)[0]:
            self.process.terminate()
            raise TimeoutError(f"Metal oracle timed out; inspect {self.log.name}")
        line=self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Metal oracle exited {self.process.poll()}; inspect {self.log.name}")
        return json.loads(line)

    def search(self, agent, return_full=False):
        start=time.perf_counter()
        def convert(tree):
            if isinstance(tree,dict):
                return {key:convert(value) for key,value in tree.items()}
            return np.asarray(tree)
        self.send(dict(params=convert(agent.network.params["modules_value"]),return_full=return_full))
        result=self.receive()
        assert result["request_sha256"] == self.request_sha256, "stale oracle response"
        assert result["scanned_valid_edges"] == len(self.valid)
        indices=np.asarray(result["indices"],np.int64)
        current=evaluate_edges(agent,self.observations,indices,return_distances=True)
        position=int(current.argmax())
        result.update(total_seconds=time.perf_counter()-start,
                      refined_max_distance=float(current[position]),
                      native_refinement_pairs=len(indices),
                      gpu_cpu_max_candidate_distance_error=float(np.max(np.abs(current-np.asarray(result["distances"])))))
        return int(indices[position]),float(current[position]),result

    def close(self):
        if self.process.poll() is None:
            self.send(dict(command="close"))
            self.process.stdin.close()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill(); self.process.wait(timeout=10)
        self.log.close()
