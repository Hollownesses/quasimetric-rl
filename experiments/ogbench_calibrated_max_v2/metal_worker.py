"""Read-only native-IQE forward port for a persistent Apple Metal oracle.

Run with the already installed PyTorch interpreter. Training remains in the
pinned JAX runtime. Requests use a length-prefixed pickle on stdin; responses
are JSON lines. This worker never updates parameters or creates synthetic data.
"""
import json
import hashlib
import pickle
from pathlib import Path
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as functional


def receive():
    header = sys.stdin.buffer.read(8)
    if not header:
        return None
    size = struct.unpack(">Q", header)[0]
    data = bytearray()
    while len(data) < size:
        chunk = sys.stdin.buffer.read(size-len(data))
        if not chunk:
            raise EOFError("incomplete oracle request")
        data.extend(chunk)
    value=pickle.loads(data)
    value["_request_sha256"]=hashlib.sha256(data).hexdigest()
    return value


def encode(x, params):
    phi = params["phi"]
    for layer in range(4):
        dense = phi[f"Dense_{layer}"]
        x = functional.linear(x,dense["weight"],dense["bias"])
        if layer != 3:
            x = functional.gelu(x, approximate="tanh")
            norm = phi[f"LayerNorm_{layer}"]
            x = functional.layer_norm(x,(512,),norm["scale"],norm["bias"],eps=1e-6)
    return x


def iqe_reference(source, target, alpha):
    x = source.reshape(-1,64,8)
    y = target.reshape(-1,64,8)
    # The native component is the union length of eight directed intervals.
    # For each interval, subtract coverage by intervals earlier in start-order.
    # Stable tie-breaking uses the coordinate index. This exact identity avoids
    # the extremely slow MPSGraph small-row stable-sort operation on this host.
    end = torch.maximum(x,y)
    a_i, a_j = x.unsqueeze(-1), x.unsqueeze(-2)
    order = torch.arange(8,device=x.device)
    earlier = (a_j<a_i) | ((a_j==a_i) & (order[None,:]<order[:,None]))
    previous = torch.where(earlier,end.unsqueeze(-2),-torch.inf).max(dim=-1).values
    components = torch.clamp(end-torch.maximum(x,previous),min=0).sum(dim=-1)
    return alpha*components.mean(dim=-1)+(1-alpha)*components.max(dim=-1).values


def iqe_adjacent(phi, alpha, library):
    components = torch.empty((len(phi)-1,64),device="mps")
    library.union_components(components,phi,components.numel())
    return alpha*components.mean(dim=-1)+(1-alpha)*components.max(dim=-1).values


def to_device(tree):
    if isinstance(tree,dict):
        return {key:to_device(value) for key,value in tree.items()}
    return torch.as_tensor(np.asarray(tree).copy(),device="mps")


def main():
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple Metal unavailable; do not silently fall back to CPU")
    torch.set_num_threads(1)
    library = torch.mps.compile_shader(Path(__file__).with_name("iqe_union.metal").read_text())
    init = receive()
    observations = torch.as_tensor(init["observations"],device="mps")
    valid = np.asarray(init["valid"],np.int64)
    batch_size, topk = init["batch_size"], init["topk"]
    print(json.dumps(dict(ready=True,torch_version=torch.__version__,numpy_version=np.__version__,
        python_version=sys.version,device="mps",dtype="float32",edges=len(valid),
        batch_size=batch_size,topk=topk,cpu_fallback=False)),flush=True)
    with torch.inference_mode():
        while True:
            request = receive()
            if request is None or request.get("command") == "close":
                return
            start = time.perf_counter()
            params = to_device(request["params"])
            # This installed MPS backend miscomputes F.linear for a transposed
            # noncontiguous weight. Materialize the native kernel transpose.
            for layer in range(4):
                dense = params["phi"][f"Dense_{layer}"]
                dense["weight"] = dense["kernel"].t().contiguous()
            alpha = torch.sigmoid(params["alpha"]["value"])
            values = torch.empty(len(observations)-1,device="mps")
            encoded_rows = 0
            for offset in range(0,len(observations)-1,batch_size):
                # Raw Metal buffer indexing requires row-major embeddings;
                # fused linear may return a tensor with transposed strides.
                phi = encode(observations[offset:offset+batch_size+1],params).contiguous()
                encoded_rows += len(phi)
                values[offset:offset+len(phi)-1] = iqe_adjacent(phi,alpha,library)
                torch.mps.synchronize()
            host = values.cpu().numpy()[valid]
            if not np.isfinite(host).all():
                raise FloatingPointError("nonfinite Metal oracle distance")
            indices = np.argpartition(host,len(host)-topk)[-topk:]
            indices = indices[np.argsort(host[indices])[::-1]]
            record = dict(indices=valid[indices].tolist(), distances=host[indices].tolist(),
                          maximum_distance=float(host.max()),
                          seconds=time.perf_counter()-start, scanned_valid_edges=len(valid),
                          scanned_adjacent_pairs=len(observations)-1,encoded_observation_rows=encoded_rows,
                          request_sha256=request["_request_sha256"])
            if request.get("return_full"):
                record["full_distances"] = host.tolist()
            print(json.dumps(record,allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
