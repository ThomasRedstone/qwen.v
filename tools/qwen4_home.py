"""Resolve the Qwen4 artifact directory from ``$QWEN4_HOME``.

The tools should not hard-code a machine-specific path. This helper reads
``QWEN4_HOME`` from the environment; if it is unset it loads a ``.env`` file
(repo root or any parent of the working directory, same file ``make`` includes)
and finally falls back to ``~/qwen4``.

    from qwen4_home import qwen4_home, qwen4_path
    core = qwen4_path("qwen4_core.q4e")   # $QWEN4_HOME/qwen4_core.q4e
"""
from __future__ import annotations

import os
from pathlib import Path

VAR = "QWEN4_HOME"


def _load_dotenv() -> None:
    """Populate os.environ from the first `.env` found walking up from CWD."""
    seen = set()
    roots = [Path.cwd(), *Path.cwd().resolve().parents, *Path(__file__).resolve().parents]
    for root in roots:
        p = root / ".env"
        if p in seen or not p.is_file():
            continue
        seen.add(p)
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip().strip('"').strip("'")
            if key and val:
                os.environ.setdefault(key, val)
        return


def qwen4_home() -> str:
    if not os.environ.get(VAR):
        _load_dotenv()
    return os.environ.get(VAR) or os.path.expanduser("~/qwen4")


def qwen4_path(*parts: str) -> str:
    return os.path.join(qwen4_home(), *parts)
