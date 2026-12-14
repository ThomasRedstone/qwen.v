"""D1 packer: `--core-only` + `--imatrix` (synthetic tiny checkpoint).

Checks that core-only skips the engram file, that the weighted pack keeps the
exact v1 header/section/block layout (same offsets, sizes, stride), that a
non-zero imatrix actually changes the packed weights, and that the output still
decodes to finite values under the reference codec.
"""

import sys
from pathlib import Path

import numpy as np

import repack
import q4format

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pack import _build_tiny_checkpoint  # noqa: E402
from test_pack_hf import _write_shards  # noqa: E402

_LAYOUT_KEYS = (
    "total_bytes", "expert_stride", "expert_bytes",
    "sec_dense_off", "sec_dense_len", "sec_shared_off", "sec_shared_len",
    "sec_lmhead_off", "sec_lmhead_len", "sec_embed_off", "sec_embed_len",
    "sec_experts_off", "sec_experts_len",
)


def _imatrix(path: Path, m: dict, seed: int) -> None:
    rng = np.random.default_rng(seed)
    D, F, L, E = m["d_model"], m["d_ff"], m["n_layers"], m["n_experts"]
    z = {}
    for l in range(L):
        z[f"attn_in.{l}"] = (rng.random(D).astype(np.float32) + np.float32(0.1))
        z[f"moe_in.{l}"] = (rng.random(D).astype(np.float32) + np.float32(0.1))
        z[f"routed_gate_up.{l}"] = (rng.random(D).astype(np.float32) + np.float32(0.1))
        z[f"shared_down.{l}"] = (rng.random(F).astype(np.float32) + np.float32(0.1))
        for e in range(E):
            z[f"routed_down.{l}.{e}"] = (rng.random(F).astype(np.float32) + np.float32(0.1))
    z["lm_head"] = (rng.random(D).astype(np.float32) + np.float32(0.1))
    np.savez(path, **z)


def test_core_only_skips_engram_and_verify(tmp_path):
    ck = tmp_path / "ck"
    _write_shards(ck, _build_tiny_checkpoint(ck))
    out = tmp_path / "out"
    repack.pack_hf(str(ck), out, "tiny", core_only=True)
    assert (out / "qwen4_core.q4e").exists()
    assert not (out / "qwen4_engram.bin").exists()
    assert repack.verify(out, core_only=True) == []


def test_imatrix_keeps_layout_changes_content(tmp_path):
    ck = tmp_path / "ck"
    _write_shards(ck, _build_tiny_checkpoint(ck))
    m = repack.model("tiny")

    ref = tmp_path / "ref"
    repack.pack_hf(str(ck), ref, "tiny", core_only=True)

    im1 = tmp_path / "im1.npz"
    _imatrix(im1, m, 1)
    wt = tmp_path / "wt"
    repack.pack_hf(str(ck), wt, "tiny", core_only=True, imatrix=str(im1))
    assert not (wt / "qwen4_engram.bin").exists()
    assert repack.verify(wt, core_only=True) == []

    hr = repack.read_header(ref / "qwen4_core.q4e")
    hw = repack.read_header(wt / "qwen4_core.q4e")
    for k in _LAYOUT_KEYS:
        assert hr[k] == hw[k], k
    assert (ref / "qwen4_core.q4e").stat().st_size == (wt / "qwen4_core.q4e").stat().st_size
    rbytes = (ref / "qwen4_core.q4e").read_bytes()
    wbytes = (wt / "qwen4_core.q4e").read_bytes()
    assert rbytes != wbytes, "imatrix was not applied"

    # A different imatrix must move the weights again (non-trivial application).
    im2 = tmp_path / "im2.npz"
    _imatrix(im2, m, 2)
    wt2 = tmp_path / "wt2"
    repack.pack_hf(str(ck), wt2, "tiny", core_only=True, imatrix=str(im2))
    assert (wt2 / "qwen4_core.q4e").read_bytes() != wbytes

    # The weighted lm-head block still decodes to finite values.
    raw = np.frombuffer(wbytes, np.uint8)
    lm_off = hw["sec_lmhead_off"]
    lm_used = m["vocab"] * (m["d_model"] // q4format.BLOCK) * q4format.BLOCK_BYTES
    aos = repack.soa_to_aos(raw[lm_off:lm_off + lm_used], m["vocab"], m["d_model"])
    dec = q4format.dequantize(aos)
    assert np.all(np.isfinite(dec))
    assert np.any(dec != 0.0)
