"""Binding for the shared four-state CPU/CUDA kernels. No Python CUDA runtime."""
import ctypes as C
import os
from pathlib import Path
from threading import Lock
from weakref import finalize

import numpy as np

PTR, ID = C.c_void_p, C.c_int64


def library_path(kind):
    base = Path(os.environ.get("FASTESTSFS_PHYLO_DIR", Path(__file__).parent / "bin"))
    return base / ("phylo_" + kind + ".so")


def _function(lib, name, result, *args):
    try:
        fn = getattr(lib, "phylo_" + name)
    except AttributeError as exc:
        raise RuntimeError(f"Incompatible native library {lib._name}; rebuild the fixed-tree backend") from exc
    fn.restype, fn.argtypes = result, args
    return fn


def _check(error):
    if error:
        raise RuntimeError(error.decode())


class NativeTree:
    def __init__(self, engine, threads):
        self.n, self.root, self.tips = len(engine.children), engine.root, len(engine.leaf_nodes)
        self.threads = threads
        cuda = engine.backend == "native-cuda"
        try:
            cpu = C.CDLL(str(library_path("cpu").resolve()))
            lib = C.CDLL(str(library_path("cuda").resolve())) if cuda else cpu
        except OSError as exc:
            raise RuntimeError(f"{engine.backend} library unavailable: {exc}") from exc
        self.cuda = cuda
        q = engine.rate_matrix
        pi = engine.frequencies
        transition = _function(cpu, "transition_log", None, C.c_int, PTR, PTR, C.c_double, PTR, PTR)
        matrices, rare = {}, {}
        for time in set(engine.length):
            matrix = np.empty((4, 4))
            logs = np.full((4, 4), np.nan)
            transition(engine.model == "JC69", q.ctypes.data, pi.ctypes.data, time, matrix.ctypes.data, logs.ctypes.data)
            if time > 0 and np.any(matrix < np.finfo(float).tiny):
                with np.errstate(divide="ignore"):
                    rare[time] = np.where(np.isnan(logs), np.log(matrix), logs)
                if not np.isfinite(rare[time]).all():
                    raise ValueError("Positive transition is outside the host's supported logarithmic range")
            matrices[time] = matrix
        engine.transition_matrices = np.stack([matrices[t] for t in engine.length])
        p = engine.transition_matrices
        allowed = ((np.arange(16)[:, None] & (1 << np.arange(4))) != 0).astype(float)
        allowed[0] = 1
        self.prior = np.log(pi)
        with np.errstate(divide="ignore"):
            leaf = np.log(allowed @ p.transpose(0, 2, 1))
            logp = np.log(p)
            for i, t in enumerate(engine.length):
                if t in rare:
                    logp[i] = rare[t]
                    for mask in range(1, 15):
                        leaf[i, mask] = np.logaddexp.reduce(logp[i][:, allowed[mask] != 0], axis=1)
            leaf[:, [0, 15]] = 0
            sparse = p.min(axis=(1, 2)) < 32*np.finfo(float).tiny
            self.model = np.column_stack((p.reshape(-1, 16), logp.reshape(-1, 16),
                                          leaf.reshape(-1, 64), sparse))
        tips = np.full(self.n, -1, np.int64)
        tips[list(engine.leaf_nodes)] = np.arange(self.tips)
        self.tree = np.concatenate((engine.postorder, np.cumsum([0, *map(len, engine.children)]),
                                    [c for kids in engine.children for c in kids], tips)).astype(np.int64)
        self.children = engine.children
        self.static = self.tree.ctypes.data, self.model.ctypes.data, self.prior.ctypes.data
        self.cached_selection = None
        if cuda:
            create = _function(lib, "cuda_create", C.c_char_p, C.POINTER(PTR), ID, ID, ID, PTR, PTR, PTR)
            self.ctx = PTR()
            self.device_lock = Lock()
            self.device_selection = None
            self.run = _function(lib, "cuda_run", C.c_char_p, PTR, ID, ID, C.c_int, PTR, PTR, PTR)
            destroy = _function(lib, "cuda_free", None, PTR)
            error = create(C.byref(self.ctx), self.n, self.root, self.tips, *self.static)
            if error:
                destroy(self.ctx)
                _check(error)
            finalize(self, destroy, self.ctx)
        else:
            self.run = _function(cpu, "cpu", C.c_char_p, ID, ID, ID, ID, ID, C.c_int, *([PTR]*6))

    def _slots(self, nodes, edges, joints):
        slots = np.full((self.n, 4), -1, np.int64)
        slots[:, 3] = 0
        fields = 1
        for col, (keys, width) in enumerate(((nodes, 4), (edges, 1), (joints, 16))):
            for k in keys:
                slots[k, col], slots[k, 3] = fields, 1
                fields += width
        for k in self.tree[:self.n]:
            if any(slots[c, 3] for c in self.children[k]):
                slots[k, 3] = 2
        return slots, fields

    def evaluate(self, masks, nodes, edges, joints):
        from .phylo_likelihood import LikelihoodResult
        selection = tuple(tuple(sorted(ks)) for ks in (nodes, edges, joints))
        cached = self.cached_selection
        if cached is None or cached[0] != selection:
            cached = self.cached_selection = selection, self._slots(*selection)
        slots, fields = cached[1]
        patterns = len(masks)
        if self.cuda:
            masks = np.ascontiguousarray(masks.T, dtype=np.uint8)
            out = np.empty((fields, patterns))
            with self.device_lock:
                changed = self.device_selection != selection
                self.device_selection = None
                _check(self.run(self.ctx, patterns, fields, changed, slots.ctypes.data,
                                masks.ctypes.data, out.ctypes.data))
                if patterns:
                    self.device_selection = selection
            out = out.T
        else:
            masks = np.ascontiguousarray(masks, dtype=np.uint8)
            out = np.empty((patterns, fields))
            _check(self.run(self.n, self.root, self.tips, patterns, fields, self.threads, *self.static,
                            slots.ctypes.data, masks.ctypes.data, out.ctypes.data))
        marginal = {k: out[:, slots[k, 0]:slots[k, 0]+4] for k in nodes}
        change = {k: out[:, slots[k, 1]] for k in edges}
        joint = {k: out[:, slots[k, 2]:slots[k, 2]+16].reshape(patterns, 4, 4) for k in joints}
        return LikelihoodResult(out[:, 0], marginal, change, joint)
