"""D1 imatrix-weighted quantisers (tools/d1_quant.c).

Gates:
1. The C/OpenMP helper matches the NumPy reference byte-for-byte (both formats).
2. Weighted scales strictly beat RTN on imatrix-weighted MSE (Q4_0 and Q3_K),
   and the unweighted path beats RTN on plain MSE (token embedding).
3. Layout is the exact v1 block layout: the output decodes under
   q4format/q3kformat and Q4_0 round-trips byte-idempotently.
4. A synthetic [512, 2048] Q3_K tensor predicts a full-32.2B-param run well
   under the offline budget.
"""

import shutil
import time

import numpy as np
import pytest

import d1_quant
import q3kformat
import q4format

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

rng = np.random.default_rng(1234)


def _weights(n_out, n_in, scale=0.02):
    return (rng.standard_normal((n_out, n_in), dtype=np.float32) * np.float32(scale)).astype(np.float32)


def _imp(n_in):
    return (rng.random(n_in, dtype=np.float32) * np.float32(10.0) + np.float32(0.1)).astype(np.float32)


def _wmse(x, dec, imp, bs):
    x = np.ascontiguousarray(x, np.float32).reshape(-1, bs)
    dec = np.ascontiguousarray(dec, np.float32).reshape(-1, bs)
    if imp is None:
        w = np.ones_like(x)
    else:
        imp = np.asarray(imp, np.float32)
        w = np.tile(imp, x.size // imp.size).reshape(-1, bs)
    return float((w * (x - dec) ** 2).sum())


def test_c_matches_numpy_reference():
    W = _weights(64, 2048)
    imp = _imp(2048)
    assert np.array_equal(d1_quant.q4_weighted(W, imp), d1_quant.q4_weighted_ref(W, imp))
    W3 = _weights(64, 2048)
    assert np.array_equal(d1_quant.q3k_weighted(W3, imp), d1_quant.q3k_weighted_ref(W3, imp))


def test_weighted_beats_rtn_q4():
    W = _weights(256, 2048)
    imp = _imp(2048)
    c = d1_quant.q4_weighted(W, imp)
    dec_c = q4format.dequantize(c)
    dec_r = q4format.dequantize(q4format.quantize(W.reshape(-1)))
    assert dec_c.size == W.size
    wc = _wmse(W, dec_c, imp, 32)
    wr = _wmse(W, dec_r, imp, 32)
    assert wc < wr * 0.98, (wc, wr)  # strictly better by >= 2%


def test_weighted_beats_rtn_q3k():
    W = _weights(128, 2048)
    imp = _imp(2048)
    c = d1_quant.q3k_weighted(W, imp)
    dec_c = q3kformat.dequantize(c)
    dec_r = q3kformat.dequantize(q3kformat.quantize(W.reshape(-1)))
    assert dec_c.size == W.size
    wc = _wmse(W, dec_c, imp, 256)
    wr = _wmse(W, dec_r, imp, 256)
    assert wc < wr * 0.98, (wc, wr)


def test_unweighted_mse_beats_rtn():
    """The token-embedding path (no imatrix) is plain-MSE-optimal, still < RTN."""
    W = _weights(256, 2048)
    dec_c = q4format.dequantize(d1_quant.q4_weighted(W, None))
    dec_r = q4format.dequantize(q4format.quantize(W.reshape(-1)))
    assert _wmse(W, dec_c, None, 32) < _wmse(W, dec_r, None, 32)


def test_layout_and_q4_idempotency():
    W = _weights(128, 2048)
    imp = _imp(2048)
    c = d1_quant.q4_weighted(W, imp)
    dec = q4format.dequantize(c)
    assert dec.size == W.size
    # Re-encoding the decoded block reproduces the same bytes (the max-magnitude
    # element keeps q=-8 for |d| <= |d0|*1.066, as in the v1 RTN codec).
    c2 = d1_quant.q4_weighted(np.ascontiguousarray(dec.reshape(W.shape), np.float32), imp)
    assert np.array_equal(c2, c)

    # Q3_K uses the v1 layout and is deterministic; v1 RTN Q3_K is itself not
    # byte-idempotent (asymmetric -4..3 range), so we only gate determinism.
    W3 = _weights(64, 2048)
    a = d1_quant.q3k_weighted(W3, imp)
    assert q3kformat.dequantize(a).size == W3.size
    assert np.array_equal(a, d1_quant.q3k_weighted(W3, imp))


@pytest.mark.parametrize("full_params", [32_212_254_720])
def test_q3k_throughput(full_params):
    W = _weights(512, 2048)  # 1,048,576 params == 256 experts * 512 * 2048 = one routed proj
    imp = _imp(2048)
    d1_quant.q3k_weighted(W, imp)  # warm up
    n = 3
    t0 = time.perf_counter()
    for _ in range(n):
        d1_quant.q3k_weighted(W, imp)
    dt = (time.perf_counter() - t0) / n
    params = W.size
    rate = params / dt
    extrap = full_params / rate
    print(f"\nQ3_K weighted: {rate/1e6:.1f} M params/s -> 32.2B in ~{extrap/60:.1f} min")
    # Loose gate: the C/OpenMP path must be far under a NumPy-scale run.
    assert extrap < 900, extrap
