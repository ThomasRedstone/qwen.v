# CPU backend

Runs the GGUF path without a GPU, nvcc or libcuda. Needs AVX2, FMA and F16C.

    make cpu                       # bin/qwen4_cpu, bin/qwen4_cpu_serve
    ./bin/qwen4_cpu --gguf-gen <model.gguf> <id,id,...> <n> <ngram.gguf> <ctx>

Server, from the repo root (then start the gateway as in the README):

    python3 tools/export_tokenizer.py <tokenizer.json> build/tokenizer.bin
    QWEN4_ENGRAM=<ngram.gguf> ./bin/qwen4_cpu_serve --serve-uds <model.gguf> build/tokenizer.bin 32 /tmp/engine.sock

Prompts run one token at a time, so long ones are slow. If the disk is slow, use
`QWEN4_KV_DISK=0`: a snapshot `fsync` that stalls for about 15 s makes the garbage
collector abort the server.

`v -d cpu` selects `src/cuda_bind_d_cpu.v` in place of `src/cuda_bind_notd_cpu.v`.
`csrc/cpu/` then supplies the same 24 driver symbols over host memory, and
`cuLaunchKernel` calls an AVX2 version of the kernel through a table generated
from `csrc/api.h` (`make kernels`). Launches are synchronous. Only the 35 kernels
the GGUF runtime uses are ported; launching any other (the `.q4e` path) returns 801.

| Variable | Meaning | Default |
|---|---|---|
| `QWEN4_CPU_THREADS` | dense kernel threads | half the CPUs, at most 32 |
| `QWEN4_EXPERT_THREADS` | routed-expert threads (CLI verbs) | 32 |
| `QWEN4_CPU_MEM_MB` | "VRAM" reported to the context planner | 8192 |
| `QWEN4_CPU_PROF=1` | per-kernel times on stderr at exit | off |

Tests: `python3 -m pytest tools/tests/test_cpu_backend.py` (quantised GEMV tests
need the `gguf` Python package).
