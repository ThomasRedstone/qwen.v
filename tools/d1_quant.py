"""D1 imatrix-weighted quantisers: ctypes bridge to build/libd1_quant.so plus a
NumPy reference used only by the tests.

The C helper emits the exact v1 AoS block layout (Q4_0 18 B/32, Q3_K 110 B/256),
so tools/q4format.dequantize / q3kformat.dequantize decode it unchanged and the
runtime kernels are untouched.

`imp` is a length-`n_in` vector of per-input-channel second moments
I_j = sum_t x[t,j]^2. `imp=None` means unweighted (I_j = 1), giving the
plain-MSE scale used for the token embedding.
"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np

import q3kformat
import q4format

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
SRC = TOOLS / "d1_quant.c"
LIB = REPO / "build" / "libd1_quant.so"

# Must match tools/d1_quant.c exactly.
Q4_GRID = (0.70, 0.75, 0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96,
           0.98, 1.00, 1.02, 1.04, 1.06)
Q3_GRID = (0.80, 0.83, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00,
           1.02, 1.04, 1.06, 1.08, 1.10, 1.12, 1.15, 1.18, 1.20)

_lib: ctypes.CDLL | None = None


def _load() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    if not LIB.exists() or LIB.stat().st_mtime < SRC.stat().st_mtime:
        LIB.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
             "-o", str(LIB), str(SRC), "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(str(LIB))
    fp = ctypes.POINTER(ctypes.c_float)
    up = ctypes.POINTER(ctypes.c_ubyte)
    for name in ("d1_q4_weighted", "d1_q3k_weighted"):
        fn = getattr(lib, name)
        fn.argtypes = [fp, fp, ctypes.c_long, ctypes.c_int, up]
        fn.restype = None
    _lib = lib
    return lib


def _call(name: str, W: np.ndarray, imp: np.ndarray | None, bs: int, bb: int) -> np.ndarray:
    W = np.ascontiguousarray(W, dtype=np.float32)
    if W.ndim != 2:
        raise ValueError("expected a 2-D (n_out, n_in) weight matrix")
    n_out, n_in = W.shape
    if n_in % bs:
        raise ValueError(f"n_in={n_in} is not a multiple of {bs}")
    nb = W.size // bs
    out = np.empty(nb * bb, dtype=np.uint8)
    fp = ctypes.POINTER(ctypes.c_float)
    ip = None
    if imp is not None:
        imp = np.ascontiguousarray(imp, dtype=np.float32)
        if imp.size != n_in:
            raise ValueError(f"imp size {imp.size} != n_in {n_in}")
        ip = imp.ctypes.data_as(fp)
    fn = getattr(_load(), name)
    fn(W.ctypes.data_as(fp), ip, nb, n_in, out.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))
    return out


def q4_weighted(W: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    """Weighted Q4_0 bytes for an (n_out, n_in) float matrix."""
    return _call("d1_q4_weighted", W, imp, q4format.BLOCK, q4format.BLOCK_BYTES)


def q3k_weighted(W: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    """Weighted Q3_K bytes for an (n_out, n_in) float matrix."""
    return _call("d1_q3k_weighted", W, imp, q3kformat.QK_K, q3kformat.BLOCK_BYTES)


# ------------------------------------------------------------ NumPy reference
# Test-only, mirrors the C control flow (block-major, same grids/rounding).

def _h(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16).astype(np.float32)


def _imp_tiled(imp: np.ndarray | None, nb: int, bs: int, n_in: int, n_out: int) -> np.ndarray:
    if imp is None:
        return np.ones((nb, bs), np.float32)
    return np.tile(np.asarray(imp, np.float32), n_out).reshape(nb, bs)


def q4_weighted_ref(W: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    W = np.ascontiguousarray(W, np.float32)
    n_out, n_in = W.shape
    bs = q4format.BLOCK
    nb = W.size // bs
    x = W.reshape(nb, bs)
    I = _imp_tiled(imp, nb, bs, n_in, n_out)
    idx = np.abs(x).argmax(1)
    mx = x[np.arange(nb), idx]
    d0 = _h(mx / np.float32(-8.0))

    def ev(d):
        inv = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, 1), 0).astype(np.float32)
        q = np.clip(np.floor(x * inv[:, None] + np.float32(0.5)), -8, 7).astype(np.int32)
        diff = x - q.astype(np.float32) * d[:, None]
        return (I * diff * diff).sum(1), q

    best_e, best_q = ev(d0)
    best_d = d0.copy()
    for f in Q4_GRID:
        if f == 1.0:
            continue
        d = _h(d0 * np.float32(f))
        e, q = ev(d)
        m = e < best_e
        best_e = np.where(m, e, best_e)
        best_d = np.where(m, d, best_d)
        best_q = np.where(m[:, None], q, best_q)
    d = _h(best_d * np.float32(0.99))
    guard = (np.abs(d) <= np.abs(d0) * np.float32(1.066)) & (d != best_d)
    e, q = ev(d)
    m = guard & (e < best_e)
    best_e = np.where(m, e, best_e)
    best_d = np.where(m, d, best_d)
    best_q = np.where(m[:, None], q, best_q)

    out = np.empty((nb, q4format.BLOCK_BYTES), np.uint8)
    bits = best_d.astype(np.float16).view(np.uint16)
    out[:, 0] = (bits & 0xFF).astype(np.uint8)
    out[:, 1] = (bits >> 8).astype(np.uint8)
    codes = (best_q + 8).astype(np.int32)
    out[:, 2:] = (codes[:, :16] | (codes[:, 16:] << 4)).astype(np.uint8)
    return out.reshape(-1)


def q3k_weighted_ref(W: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    W = np.ascontiguousarray(W, np.float32)
    n_out, n_in = W.shape
    bs = q3kformat.QK_K
    nb = W.size // bs
    x = W.reshape(nb, q3kformat.N_SUB, q3kformat.SUB)
    I = _imp_tiled(imp, nb, bs, n_in, n_out).reshape(nb, q3kformat.N_SUB, q3kformat.SUB)
    maxabs = np.abs(x).max(2)
    ideal = maxabs / np.float32(4.0)
    dmax_ideal = ideal.max(1)
    d0 = _h(np.where(dmax_ideal > 0, dmax_ideal / np.float32(31.0), 0))

    def ev(d):
        ms = np.clip(np.rint(ideal / np.where(d[:, None] != 0, d[:, None], 1)), 0, 31).astype(np.float32)
        ms = np.where(d[:, None] != 0, ms, 0)
        dl = d[:, None] * ms
        inv = np.where(dl != 0, np.float32(1.0) / np.where(dl != 0, dl, 1), 0).astype(np.float32)
        q = np.clip(np.rint(x * inv[:, :, None]), -4, 3).astype(np.int32)
        diff = x - q.astype(np.float32) * dl[:, :, None]
        return (I * diff * diff).sum((1, 2)), ms, q

    best_e, best_ms, best_q = ev(d0)
    best_d = d0.copy()
    for f in Q3_GRID:
        if f == 1.0:
            continue
        d = _h(d0 * np.float32(f))
        e, ms, q = ev(d)
        m = e < best_e
        best_e = np.where(m, e, best_e)
        best_d = np.where(m, d, best_d)
        best_ms = np.where(m[:, None], ms, best_ms)
        best_q = np.where(m[:, None, None], q, best_q)
    # 1-pass coordinate: each sub-block's multiplier +/-1.
    for s in range(q3kformat.N_SUB):
        cur = best_ms[:, s].astype(np.int32)
        dl_cur = best_d * cur.astype(np.float32)
        def suberr(mv):
            dl = best_d * mv.astype(np.float32)
            inv = np.where(dl != 0, np.float32(1.0) / np.where(dl != 0, dl, 1), 0).astype(np.float32)
            q = np.clip(np.rint(x[:, s, :] * inv[:, None]), -4, 3).astype(np.int32)
            diff = x[:, s, :] - q.astype(np.float32) * dl[:, None]
            return (I[:, s, :] * diff * diff).sum(1), q
        cur_e, cur_q = suberr(cur)
        for delta in (-1, 1):
            cand = np.clip(cur + delta, 0, 31)
            ce, cq = suberr(cand)
            take = (cand != cur) & (ce < cur_e)
            cur = np.where(take, cand, cur)
            cur_e = np.where(take, ce, cur_e)
            cur_q = np.where(take[:, None], cq, cur_q)
        best_ms[:, s] = cur
        best_q[:, s, :] = cur_q

    out = np.empty((nb, q3kformat.BLOCK_BYTES), np.uint8)
    u = (best_q + 4).astype(np.uint8)  # 0..7
    low2 = u & 0x03
    high = (u >> 2) & 0x01
    qs = np.zeros((nb, 64), np.uint8)
    hm = np.zeros((nb, 32), np.uint8)
    for s in range(q3kformat.N_SUB):
        g = s >> 3
        lane = s & 1
        shift = 2 * ((s >> 1) & 3)
        bit = s >> 1
        qs[:, g * 32 + lane * 16: g * 32 + lane * 16 + 16] |= (low2[:, s, :] << shift)
        hm[:, lane * 16: lane * 16 + 16] |= (high[:, s, :] << bit)
    s6 = (best_ms.astype(np.uint8) + np.uint8(32))
    sc = q3kformat.pack_scales(s6)
    out[:, 0:32] = hm
    out[:, 32:96] = qs
    out[:, 96:108] = sc
    bits = best_d.astype(np.float16).view(np.uint16)
    out[:, 108] = (bits & 0xFF).astype(np.uint8)
    out[:, 109] = (bits >> 8).astype(np.uint8)
    return out.reshape(-1)
