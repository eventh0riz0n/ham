#!/usr/bin/env python3
"""Fail closed when HAM's local embedding runtime is unusable."""

from __future__ import annotations

import math
import sys
import warnings
from importlib.metadata import version

# Must match runtime-requirements.txt and plugin.yaml pip_dependencies.
EXPECTED = {
    "fastembed": ("0.8.0",),
    "numpy": ("2.5.4",),
    "onnxruntime": ("1.27.0",),
}
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIMENSIONS = 384


def main() -> int:
    try:
        installed = {name: version(name) for name in EXPECTED}
        mismatches = {
            name: {"expected": expected, "installed": installed[name]}
            for name, expected in EXPECTED.items()
            if installed[name] not in expected
        }
        if mismatches:
            raise RuntimeError(f"version mismatch: {mismatches}")

        warnings.filterwarnings(
            "ignore",
            message=r"The model .* now uses mean pooling instead of CLS embedding.*",
            category=UserWarning,
        )
        from fastembed import TextEmbedding

        vector = list(next(iter(TextEmbedding(model_name=MODEL).embed(["ham-runtime-probe"]))))
        if len(vector) != DIMENSIONS or not all(
            math.isfinite(float(value)) for value in vector
        ):
            raise RuntimeError(
                f"invalid embedding: dimensions={len(vector)}, expected={DIMENSIONS}"
            )
    except Exception as exc:
        print(
            f"HAM runtime dependency check FAILED: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    print(
        "HAM runtime dependency check OK: "
        + ", ".join(f"{name}={installed[name]}" for name in sorted(installed))
        + f", model={MODEL}, dimensions={DIMENSIONS}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
