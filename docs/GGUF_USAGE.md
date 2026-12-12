# GGUF engine quick start

The binary `bin/qwen4_gp107` drives two engines from one dispatch table:

| engine | artifact | loaders / kernels |
| --- | --- | --- |
| `.q4e` | `qwen4_core.q4e` (+ `qwen4_engram.bin`) | `src/model.v`, Q4_0/Q3_K kernels |
| GGUF | `Qwen4-…-IQ3_XXS-…gguf` (+ `qwen4_engram.bin`) | `src/gguf_model.v`, IQ3_S GPU + AVX2 routed experts |

Both use the same Engram file for the Layer-1 PLE, the same `tokenizer.json`,
and the same greedy sampler, so outputs are directly comparable.

## Configuration (`.env`)

Set `QWEN4_HOME` to the directory holding the artifacts, either in a local
`.env` (gitignored; copy `.env.example`) or in the environment:

```sh
cp .env.example .env        # then edit QWEN4_HOME, or:
export QWEN4_HOME=/path/to/qwen4
```

`make` loads `.env` automatically (`-include .env`) and exports `QWEN4_HOME` to
its recipes; `tools/chat.py` and `tools/bench_router_skew.py` resolve it via
`tools/qwen4_home.py` (falling back to `~/qwen4`). The examples below use
`$QWEN4_HOME`.

## Build

```sh
make kernels        # regenerate src/kernels.v from csrc/api.h
make bin/qwen4_gp107
```

## Chat (`tools/chat.py`)

`chat.py` is the tokenizer bridge (the engine takes raw token ids). It needs the
`tokenizers` package once:

```sh
pip install --target build/pydeps tokenizers
```

`.q4e`:

```sh
python3 tools/chat.py \
  --tokenizer "$QWEN4_HOME/tokenizer.json" \
  --core "$QWEN4_HOME/qwen4_core.q4e" \
  --prompt "What is the capital of France?" --n 128
```

GGUF (add `--gguf --engram`, point `--core` at the `.gguf`):

```sh
python3 tools/chat.py \
  --tokenizer "$QWEN4_HOME/tokenizer.json" \
  --core "$QWEN4_HOME/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" \
  --gguf --engram "$QWEN4_HOME/qwen4_engram.bin" --ctx 4096 \
  --prompt "What is the capital of France?" --n 128
```

Add `--interactive` to keep one `--serve`/`--gguf-serve` process alive across
turns; `--no-think` / `--show-think` control the reasoning block.

## Engine CLI (no Python)

All commands are `bin/qwen4_gp107 <verb> …`.

```sh
GGUF="$QWEN4_HOME/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
ENGRAM="$QWEN4_HOME/qwen4_engram.bin"
CORE="$QWEN4_HOME/qwen4_core.q4e"
```

Greedy generation (`--gguf-gen <model> <ids> <n> [engram| -] [ctx]`):

```sh
bin/qwen4_gp107 --gguf-gen "$GGUF" 100,200,300 32 "$ENGRAM" 4096
```

Long-lived server (`--gguf-serve <model> <engram| -> <threads> <ctx>`), line
protocol identical to `--serve` (`RESET`, `GEN <n> <temp> <seed> <stop> <id…>`,
`QUIT`):

```sh
printf 'RESET\nGEN 32 0 0 0 100,200,300\nQUIT\n' | \
  bin/qwen4_gp107 --gguf-serve "$GGUF" "$ENGRAM" 6 4096
```

Per-stage profile (`--gguf-profile <model> <ids> <n> [engram| -] [ctx]`) prints
`hc/gdn/qsa/ple/moe_cpu/moe_gpu/head` ms/token:

```sh
bin/qwen4_gp107 --gguf-profile "$GGUF" 100,200,300 24 "$ENGRAM" 4096
```

Teacher-forced NLL/PPL over a raw token stream (`@file` or comma ids); prints one
`NLL <pos> <target> <top1> <nll>` per token plus `NLLSUM`:

```sh
bin/qwen4_gp107 --gguf-eval-nll "$GGUF" @prompt_ids.txt "$ENGRAM" 4096
```

Isolated per-signature GEMV bandwidth (`--gguf-bench <model> [iters]`).

## Gateway / HUD (shared UDS)

`bin/qwen4_serve --serve-uds <artifact> build/tokenizer.bin <threads> <sock>` serves
either engine: it infers GGUF vs `.q4e` from the artifact extension and speaks the
same NDJSON protocol (`harness/docs/PROTOCOL.md`). So the Bun gateway/HUD selects the
engine purely by which file it is pointed at:

```sh
# .q4e
./bin/qwen4_serve --serve-uds "$QWEN4_HOME/qwen4_core.q4e" build/tokenizer.bin 6 /tmp/engine.sock
# GGUF (Engram from QWEN4_ENGRAM or a sibling qwen4_engram.bin; ctx auto-sized from
# the VRAM plan, same ladder as .q4e; QWEN4_CTX overrides it)
./bin/qwen4_serve --serve-uds "$GGUF" build/tokenizer.bin 6 /tmp/engine.sock
# QWEN4_CTX=16384 ./bin/qwen4_serve ...   # explicit override
```

The HUD's **Engine Control** card lists the artifacts found under `$HOME/qwen4`
(plus `QWEN4_CORE` / `QWEN4_GGUF` / `QWEN4_ARTIFACTS`); START sends the selected path
to `POST /control/engine/start {"core": …}`. The GGUF UDS path cold-prefills each
request (no incremental prefix cache); `.q4e` keeps its prefix cache.

## IQ3_S expert pinning

By default the GGUF engine pins the hottest full-IQ3_S routed experts into spare
VRAM and runs them on the GPU alongside the 6-thread AVX2 pool. The pin order is
auto-discovered from `<model_dir>/iq3_router_freq.txt` or
`tools/data/iq3_router_freq.txt`; with no table and no explicit budget, pinning
is off (no wasted VRAM).

```sh
--gguf-pin-mb 0                 # disable (CPU-only A/B baseline)
--gguf-pin-mb 1200              # explicit MiB budget
--gguf-pin-mb -1                # auto-size from free VRAM minus 384 MiB
--gguf-pin-order my_freq.txt    # explicit "layer expert count" table
```

Regenerate a table on the real model:

```sh
bin/qwen4_gp107 --gguf-trace-router "$GGUF" @prompt_ids.txt 0 \
  build/ref/iq3_router_freq.txt "$ENGRAM" 4096
```

## Which engine?

Measured on this machine (identical Engram/tokenizer, greedy, sequential):

| metric | IQ3_XXS (GGUF) | `.q4e` |
| --- | ---: | ---: |
| teacher-forced PPL (overall) | **2.276** | 2.519 |
| PPL — prose / code / math | **4.47** / 1.33 / **1.99** | 5.48 / **1.34** / 2.17 |
| hard-task battery | 7/8 | 7/8 |
| decode | ~13 tok/s | **~25 tok/s** |
| peak VRAM | 3650 MiB | 3644 MiB |
| peak host RSS | **2.7 GiB** | 13.3 GiB |

**Keep both:** `.q4e` is the fast path (~1.9× decode); IQ3_XXS is the quality /
low-host-RAM path (~10% lower PPL, ~5× less RSS) at equal VRAM. Details and the
per-domain numbers are in `docs/GGUF_PHASE5.md` (Phase 5c).
