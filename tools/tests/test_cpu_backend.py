"""CPU backend (csrc/cpu/): every kernel against a NumPy reference.

The shared library is driven through the same entry points the V runtime uses
(cuModuleGetFunction + cuLaunchKernel), so the generated thunks are covered too.
"""

from __future__ import annotations

import ctypes as C
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CPU = ROOT / "csrc" / "cpu"
CFLAGS = "-O3 -mavx2 -mfma -mf16c -pthread -std=c11 -Wall -Wextra -Werror -fPIC -shared".split()


def _has_avx2() -> bool:
    try:
        return "avx2" in Path("/proc/cpuinfo").read_text()
    except OSError:
        return False


pytestmark = pytest.mark.skipif(shutil.which("gcc") is None or not _has_avx2(),
                                reason="needs gcc and AVX2")


class Backend:
    def __init__(self, path: Path):
        self.lib = C.CDLL(str(path))
        ctx = C.c_void_p()
        assert self.lib.cuInit(0) == 0
        assert self.lib.cuDevicePrimaryCtxRetain(C.byref(ctx), 0) == 0

    def handle(self, name: str) -> C.c_void_p:
        fn = C.c_void_p()
        assert self.lib.cuModuleGetFunction(C.byref(fn), None, name.encode()) == 0, name
        return fn

    def launch(self, name: str, *args) -> int:
        """Arrays pass as u64 device pointers, Python ints as i32, floats as f32."""
        vals = []
        for a in args:
            if isinstance(a, np.ndarray):
                assert a.flags.c_contiguous
                vals.append(C.c_uint64(a.ctypes.data))
            elif isinstance(a, float):
                vals.append(C.c_float(a))
            else:
                vals.append(C.c_int(a))
        params = (C.c_void_p * len(vals))(*[C.cast(C.byref(v), C.c_void_p) for v in vals])
        return self.lib.cuLaunchKernel(self.handle(name), *[C.c_uint(1)] * 6, C.c_uint(0),
                                       None, params, None)

    def __call__(self, name: str, *args) -> None:
        assert self.launch("qwen4_" + name, *args) == 0


@pytest.fixture(scope="module")
def be(tmp_path_factory):
    so = tmp_path_factory.mktemp("cpu") / "libcpu.so"
    srcs = [str(CPU / f) for f in ("cuda_cpu.c", "pool_cpu.c", "kernels_cpu.c")]
    r = subprocess.run(["gcc", *CFLAGS, "-I", str(CPU), "-I", str(ROOT / "csrc"), "-o", str(so),
                        *srcs, "-lm"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return Backend(so)


@pytest.fixture
def rng():
    return np.random.default_rng(7)


def f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def out(*shape, dtype=np.float32):
    return np.zeros(shape, dtype=dtype)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def silu(x):
    return np.asarray(x, np.float64) * sig(x)


def norm(x, w, eps):  # (1 + w) RMSNorm over the last axis
    x = x.astype(np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * (1.0 + w)


def rope(x, c, s, rot):
    h, y = rot // 2, x.copy()
    y[..., :h] = x[..., :h] * c - x[..., h:rot] * s
    y[..., h:rot] = x[..., h:rot] * c + x[..., :h] * s
    return y


def q8_1(x):
    x = f32(x).reshape(-1, 32)
    amax = np.abs(x).max(1)
    inv = np.divide(np.float32(127), amax, out=np.zeros_like(amax), where=amax > 0)
    q = np.rint(x * inv[:, None]).astype(np.int8)
    d = amax / np.float32(127)
    return q.reshape(-1), d, d * q.sum(1, dtype=np.int32).astype(np.float32)


def close(a, b, rtol=1e-5, atol=1e-6):
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)


# ------------------------------------------------------------ generated files

def test_generated_files_fresh():
    import gen_kernels
    protos, dispatch = gen_kernels.render_cpu()
    assert (CPU / "protos.inc").read_text() == protos
    assert (CPU / "dispatch.inc").read_text() == dispatch


def test_every_gguf_runtime_kernel_is_ported():
    import gen_kernels
    used = set(re.findall(r"kt\.(qwen4_\w+)\(", (ROOT / "src" / "gguf_model.v").read_text()))
    protos, _ = gen_kernels.render_cpu()
    assert used and used <= set(re.findall(r"void (qwen4_\w+)\(", protos))


def test_header_declares_the_bound_driver_surface():
    bound = set(re.findall(r"fn C\.(cu\w+)\(", (ROOT / "src" / "cuda_drv.v").read_text()))
    assert bound == set(re.findall(r"^int (cu\w+)\(", (CPU / "cuda.h").read_text(), re.M))


def test_unported_kernel_resolves_but_refuses_to_run(be):
    assert be.launch("qwen4_gemv_q4_0", 0) == 801


def test_memory_accounting(be):
    free0, free1, total, p = (C.c_uint64() for _ in range(4))
    be.lib.cuMemGetInfo_v2(C.byref(free0), C.byref(total))
    assert be.lib.cuMemAlloc_v2(C.byref(p), C.c_uint64(3 << 20)) == 0
    be.lib.cuMemGetInfo_v2(C.byref(free1), C.byref(total))
    assert free0.value - free1.value == 4 << 20 and p.value % (2 << 20) == 0
    assert be.lib.cuMemAlloc_v2(C.byref(p), C.c_uint64(1 << 50)) == 2
    assert be.lib.cuMemFree_v2(C.c_uint64(p.value)) == 0
    be.lib.cuMemGetInfo_v2(C.byref(free1), C.byref(total))
    assert free1.value == free0.value


# ----------------------------------------------------------------------- GEMV

GEMV = {"q8_0": 8, "q8_0_wide": 8, "q4_k": 12, "q5_k": 13, "q6_k": 14, "iq4_xs": 23, "iq3_s": 21}
SCALE_AT = {8: (0,), 12: (0, 2), 13: (0, 2), 14: (208,), 23: (0,), 21: (0,)}  # fp16 fields


@pytest.mark.parametrize("n_in,n_out", [(256, 3), (2048, 512), (8192, 260)])
@pytest.mark.parametrize("name", GEMV)
def test_gemv_quant(be, rng, name, n_in, n_out):
    gguf = pytest.importorskip("gguf")
    from gguf.quants import dequantize
    qt = gguf.GGMLQuantizationType(GEMV[name])
    per, size = gguf.GGML_QUANT_SIZES[qt]
    nb = n_in // per * n_out
    w = rng.integers(0, 256, (nb, size), dtype=np.uint8)
    if GEMV[name] == 8:  # quantisers never emit -128
        w[:, 2:][w[:, 2:] == 128] = 129
    for at in SCALE_AT[GEMV[name]]:
        w[:, at:at + 2] = rng.uniform(1e-3, 2e-3, nb).astype("<f2").view(np.uint8).reshape(nb, 2)
    q, d, s = q8_1(rng.normal(size=n_in))
    W = dequantize(w.reshape(n_out, -1), qt).astype(np.float64).reshape(n_out, n_in)
    x = (q.reshape(-1, 32) * d[:, None].astype(np.float64)).reshape(-1)
    y = out(n_out)
    be(f"gemv_gguf_{name}", w, q, d, *([s] if name in ("q4_k", "q5_k") else []), n_in, n_out, y)
    close(y, W @ x, rtol=0, atol=2e-6 * np.abs(W @ np.diag(x) if n_in < 512 else W * x).sum(1).max())


@pytest.mark.parametrize("n_in,n_out", [(64, 5), (100, 7), (2048, 512)])
def test_gemv_float(be, rng, n_in, n_out):
    W, x = f32(rng.normal(size=(n_out, n_in))), f32(rng.normal(size=n_in))
    y = out(n_out)
    be("gemv_gguf_f32", W, x, n_in, n_out, y)
    close(y, W.astype(np.float64) @ x, atol=1e-4)
    b = (W.view(np.uint32) >> 16).astype(np.uint16)
    be("gemv_gguf_bf16", b, x, n_in, n_out, y)
    close(y, (b.astype(np.uint32) << 16).view(np.float32).astype(np.float64) @ x, atol=1e-4)


# ------------------------------------------------------------------ vector ops

@pytest.mark.parametrize("n", [8, 13, 2048])
def test_vector_ops(be, rng, n):
    a, b = f32(rng.normal(size=n) * 30), f32(rng.normal(size=n))
    y = out(n)
    be("add_residual", a, b, y, n); close(y, a + b)
    be("silu_scale", a, y, n, 0.5); close(y, silu(a * 0.5))
    be("swiglu_f32", a, b, y, n); close(y, silu(a) * b)
    y[:] = a; be("axpy_f32", y, b, 0.25, n); close(y, a + 0.25 * b, atol=1e-5)
    y[:] = a; be("shared_expert_gate_f32", b, b, y, n); close(y, a * sig(b.astype(np.float64) @ b))
    be("zero_f32", y, n); assert not y.any()


def test_silu_extremes_stay_finite(be):
    x, y = f32([-1e4, -200, -90, 0, 90, 200, 1e4, -0.0]), out(8)
    be("silu_scale", x, y, 8, 1.0)
    close(y, [0, 0, 0, 0, 90, 200, 1e4, 0])


def test_argmax_ties(be):
    x, o = f32([1, 5, 2, 5, 5]), out(1, dtype=np.int32)
    be("argmax_f32", x, o, 5)
    assert o[0] == 1


def test_quant_q8_1(be, rng):
    x = f32(rng.normal(size=2048))
    x[64:96] = 0
    x[96:128] = f32(np.arange(32) - 15.5)  # amax 16.5
    q, d, s = out(2048, dtype=np.int8), out(64), out(64)
    be("quant_q8_1", x, q, d, s, 2048)
    rq, rd, rs = q8_1(x)
    assert (q == rq).all() and (d == rd).all()
    close(s, rs)


def test_rmsnorm_and_hc_norm(be, rng):
    x, w = f32(rng.normal(size=(4, 2048))), f32(rng.normal(size=(4, 2048)) * 0.1)
    y, y2 = out(4, 2048), out(4, 2048)
    be("rmsnorm_grouped_f32", x, w, y, 4, 2048, 1e-6)
    close(y, norm(x, w, 1e-6))
    q, d, s = out(8192, dtype=np.int8), out(256), out(256)
    be("hc_norm_quant", x, w, y2, q, d, s, 4, 2048, 1e-6)
    assert (y2 == y).all() and (q == q8_1(y)[0]).all()


# ------------------------------------------------------------ hyper-connections

def test_hc(be, rng):
    down = f32(rng.normal(size=260) * 20)
    ref = down.copy()
    inj, q, d, s = out(4), out(256, dtype=np.int8), out(8), out(8)
    be("hc_down_split", down, inj, q, d, s, 256, 4, 0.0625)
    close(inj, 2 * sig(ref[256:] * 0.0625))
    close(down[:256], silu(ref[:256] * 0.0625))
    assert (q == q8_1(down[:256])[0]).all()

    u, xn, m = f32(rng.normal(size=(4, 2048))), f32(rng.normal(size=(4, 2048))), out(2048)
    be("hc_sig_reduce", u, xn, m, 2048, 4)
    close(m, (sig(u) * xn).mean(0))

    h, y = f32(rng.normal(size=(4, 2048))), f32(rng.normal(size=2048))
    want = h + inj[:, None] * y
    be("hc_post", h, inj, y, 2048)
    close(h, want)


def test_router_top8(be, rng):
    logits = f32(rng.normal(size=256))
    logits[[9, 40, 200]] = 6.0  # a three-way tie at the top
    pkt = np.zeros(2624, np.uint8)
    be("router_top8", logits, pkt)
    ids = np.lexsort((np.arange(256), -logits))[:8]
    assert (pkt[2592:2608].view(np.uint16) == ids).all()
    e = np.exp(logits[ids].astype(np.float64))
    close(pkt[2560:2592].view(np.float32), e / e.sum())


# ------------------------------------------------------------------------ QSA

def test_head_norm_rope_and_deinterleave(be, rng):
    x, w = f32(rng.normal(size=(16, 256))), f32(rng.normal(size=256) * 0.1)
    t = rng.uniform(0, 6, 32)
    c, s = f32(np.cos(t)), f32(np.sin(t))
    want = rope(norm(x, w, 1e-6), c, s, 64)
    be("head_norm_rope_f32", x, w, c, s, x, 16, 256, 64, 1e-6)  # in place, as the runtime does
    close(x, want, atol=1e-5)
    qg, q, g = f32(rng.normal(size=(16, 2, 256))), out(16, 256), out(16, 256)
    be("qsa_deinterleave_qg", qg, q, g, 16, 256)
    assert (q == qg[:, 0]).all() and (g == qg[:, 1]).all()


def test_indexer_append(be, rng):
    cache, roll = out(3, 128), out(128)
    w, t = f32(rng.normal(size=128) * 0.1), rng.uniform(0, 6, 32)
    c, s = f32(np.cos(t)), f32(np.sin(t))
    k = f32(rng.normal(size=(8, 128)))
    for p in range(8):
        be("qsa_indexer_append", cache, roll, k[p], w, c, s, 1e-6, p, 64)
    want = rope(norm(k.reshape(2, 4, 128).mean(1), w, 1e-6), c, s, 64)
    close(cache[:2], want, atol=1e-5)
    assert not cache[2].any() and not roll.any()


@pytest.mark.parametrize("n_valid,bypass", [(3, 1), (4 * 300 + 2, 1), (4 * 2000 + 1, 0)])
def test_qsa_index(be, rng, n_valid, bypass):
    ng = n_valid // 4
    q, k = f32(rng.normal(size=(4, 128))), f32(rng.normal(size=(max(ng, 1), 128)))
    sc, act, n = out(ng + 1), out(ng + 1, dtype=np.uint16), out(1, dtype=np.int32)
    be("qsa_index", q, k, n_valid, bypass, sc, act, n)
    close(sc[:ng], np.maximum(q.astype(np.float64) @ k[:ng].T, 0).sum(0) / np.sqrt(128), atol=1e-5)
    if ng <= 512:
        assert n[0] == ng and (act[:ng] == np.arange(ng)).all()
        return
    assert n[0] == 512 and len(set(act[:512])) == 512
    bins = (sc[:ng].view(np.uint32) | 0x80000000) >> 24
    cut = bins[act[:512]].min()
    assert set(np.flatnonzero(bins > cut)) <= set(act[:512])


@pytest.mark.parametrize("n_active,n_tail", [(0, 1), (1, 3), (40, 2), (512, 0)])
def test_qsa_attend(be, rng, n_active, n_tail):
    ntok = 4 * max(n_active * 2, 1) + 4
    raw = rng.integers(-127, 128, (2, ntok, 2, 8, 32)).astype(np.int8)
    d = rng.uniform(5e-3, 2e-2, (2, ntok, 2, 8)).astype(np.float16)
    blk = np.zeros((2, ntok, 2, 8, 34), np.uint8)
    blk[..., :2] = d[..., None].copy().view(np.uint8)
    blk[..., 2:] = raw.view(np.uint8)
    kv = (raw * d[..., None].astype(np.float64)).reshape(2, ntok, 2, 256)
    active = np.sort(rng.permutation(n_active * 2)[:n_active]).astype(np.uint16)
    tail = ntok - 4
    q, gate = f32(rng.normal(size=(16, 256))), f32(rng.normal(size=(16, 256)))
    po, pm, pl, y = out(128, 256), out(128), out(128), out(16, 256)
    if not n_active:
        active = out(1, dtype=np.uint16)
    be("qsa_attend_q8", q, blk[0].copy(), blk[1].copy(), active, n_active, tail, n_tail, po, pm, pl)
    be("qsa_reduce_gate", po, pm, pl, gate, y)
    toks = [int(g) * 4 + i for g in active[:n_active] for i in range(4)]
    toks += list(range(tail, tail + n_tail))
    for h in range(16):
        k, v = kv[0][toks, h // 8], kv[1][toks, h // 8]
        s = k @ q[h].astype(np.float64) / 16.0
        p = np.exp(s - s.max())
        close(y[h], sig(gate[h]) * (p / p.sum() @ v), rtol=1e-4, atol=1e-5)


# ------------------------------------------------------------------ PLE and GDN

def test_ple(be, rng):
    key, qry = f32(rng.normal(size=(4, 2048))), f32(rng.normal(size=(4, 2048)))
    val, g = f32(rng.normal(size=2048)), out(4, 2048)
    be("ple_gate", key, qry, val, g, 2048)
    a = (key.astype(np.float64) * qry).sum(1) / np.sqrt(2048)
    close(g, sig(np.copysign(np.sqrt(np.maximum(np.abs(a), 1e-6)), a))[:, None] * val)

    w, st, y = f32(rng.normal(size=(64, 4))), out(64, 9), out(64)
    xs = f32(rng.normal(size=(14, 64)))
    pad = np.vstack([np.zeros((9, 64)), xs])
    for t in range(14):
        be("ple_conv", xs[t], w, st, y, 64)
        close(y, silu(sum(w[:, i] * pad[t + 9 - 3 * (3 - i)] for i in range(4))), atol=1e-5)


def test_conv_gates_l2norm(be, rng):
    w, ring, y = f32(rng.normal(size=(8192, 4))), out(8192, 3), out(8192)
    xs = f32(rng.normal(size=(6, 8192)))
    pad = np.vstack([np.zeros((3, 8192)), xs])
    for t in range(6):
        be("conv_step", ring, w, xs[t], y, 8192, 4)
        close(y, silu(sum(w[:, i] * pad[t + i] for i in range(4))), atol=1e-5)

    a, b = f32([-30, -1, 0, 5, 19, 25, 60, 2]), f32(rng.normal(size=8))
    al, dt, dec, beta = f32(rng.normal(size=8) - 3), f32(rng.normal(size=8)), out(8), out(8)
    be("gdn_gates", a, b, al, dt, dec, beta, 8)
    close(dec, np.exp(-np.exp(al.astype(np.float64)) * np.logaddexp(0, a.astype(np.float64) + dt)))
    close(beta, sig(b))

    q, k = f32(rng.normal(size=(16, 128))), f32(rng.normal(size=(16, 128)))
    q0, k0 = q.astype(np.float64), k.astype(np.float64)
    be("gdn_l2norm", q, k, 16, 128, 1e-6)
    close(q, q0 / np.sqrt((q0 ** 2).sum(1, keepdims=True) + 1e-6) / np.sqrt(128))
    close(k, k0 / np.sqrt((k0 ** 2).sum(1, keepdims=True) + 1e-6))


def test_gdn_step(be, rng):
    S = f32(rng.normal(size=(32, 128, 128)))
    q, k = f32(rng.normal(size=(16, 128)) * 0.1), f32(rng.normal(size=(16, 128)) * 0.1)
    v, z = f32(rng.normal(size=(32, 128))), f32(rng.normal(size=(32, 128)))
    dec, beta, nw = f32(rng.uniform(size=32)), f32(rng.uniform(size=32)), f32(rng.normal(size=128))
    y = out(32, 128)
    R = S.astype(np.float64) * dec[:, None, None]
    hk = np.arange(32) & 15
    dv = beta[:, None] * (v - np.einsum("hrc,hc->hr", R, k[hk]))
    R += dv[:, :, None] * k[hk][:, None, :]
    o = np.einsum("hrc,hc->hr", R, q[hk])
    be("gdn_step_tiled", S, q, k, v, dec, beta, z, nw, y, 1e-6)
    close(S, R, atol=1e-5)
    close(y, o / np.sqrt((o ** 2).mean(1, keepdims=True) + 1e-6) * nw * sig(z), rtol=1e-4, atol=1e-5)
