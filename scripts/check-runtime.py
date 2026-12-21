#!/usr/bin/env python3
"""Fail closed when HAM's local embedding runtime is unusable.

The embedding probe decides: fastembed must load the model and return one
finite 384-dimensional vector. The allowed versions are declared only in
runtime-requirements.txt and plugin.yaml; the installed versions are printed
for diagnostics, never compared against a second list here.
"""

from __future__ import annotations

import math
import sys
import warnings
from importlib.metadata import PackageNotFoundError, version

PACKAGES = ("fastembed", "numpy", "onnxruntime")
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIMENSIONS = 384


def _installed() -> str:
    found = []
    for name in PACKAGES:
        try:
            found.append(f"{name}={version(name)}")
        except PackageNotFoundError:
            found.append(f"{name}=missing")
    return ", ".join(found)


def main() -> int:
    try:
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
            f"HAM runtime dependency check FAILED: {type(exc).__name__}: {exc} "
            f"({_installed()})",
            file=sys.stderr,
        )
        return 1

    print(
        f"HAM runtime dependency check OK: {_installed()}, "
        f"model={MODEL}, dimensions={DIMENSIONS}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
