#!/usr/bin/env bash
# Install HAM's local-embedding runtime (version ranges in
# runtime-requirements.txt) into Hermes' Python environment.
# usage: scripts/install-runtime-deps.sh [/path/to/hermes/venv/bin/python]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${1:-}"
UV_BIN="${UV_BIN:-$(command -v uv || true)}"
CHECK_SCRIPT="${HAM_RUNTIME_CHECK:-$SCRIPT_DIR/check-runtime.py}"

if [[ -z "$PYTHON_BIN" ]]; then
  HERMES_BIN="$(readlink -f "$(command -v hermes)")"
  PYTHON_BIN="$(dirname "$HERMES_BIN")/python"
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  printf 'HAM dependency install failed: Python is not executable: %s\n' "$PYTHON_BIN" >&2
  exit 2
fi

if [[ ! -x "$UV_BIN" ]]; then
  printf 'HAM dependency install failed: uv is not executable: %s\n' "$UV_BIN" >&2
  exit 2
fi

# Healthy restarts must not contact a package index or rewrite the venv. The
# check is a real embedding probe, so a working runtime is kept as it is.
if "$PYTHON_BIN" "$CHECK_SCRIPT" >/dev/null 2>&1; then
  exit 0
fi

# Prefer the local uv cache so a reinstall also works offline; use the package
# index only when the cache cannot satisfy the ranges. Installed packages that
# already satisfy a range (for example the numpy Hermes ships) are kept.
if ! "$UV_BIN" pip install --offline \
  --python "$PYTHON_BIN" \
  --requirement "$PLUGIN_DIR/runtime-requirements.txt"; then
  "$UV_BIN" pip install \
    --python "$PYTHON_BIN" \
    --requirement "$PLUGIN_DIR/runtime-requirements.txt"
fi

"$PYTHON_BIN" "$CHECK_SCRIPT"
