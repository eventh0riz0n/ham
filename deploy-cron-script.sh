#!/usr/bin/env bash
# Optional weekly HAM hygiene: merge near-duplicate facts, decay stale
# importance, prune long-superseded rows. Deterministic — no LLM. Not needed
# for normal operation; see "Maintenance" in README.md before scheduling it.
set -euo pipefail
HERMES="${HERMES:-$(command -v hermes || true)}"
if [[ -z "$HERMES" ]]; then
  echo "hermes executable not found; set HERMES or add it to PATH" >&2
  exit 127
fi
out="$("$HERMES" ham consolidate 2>&1 | tail -5)"
stats="$("$HERMES" ham status 2>&1 | tail -20)"
echo "HAM weekly consolidate: ${out}"
echo "${stats}"
