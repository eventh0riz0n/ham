"""The runtime check and installer, exercised without the real model.

``scripts/check-runtime.py`` runs against a fake ``fastembed`` package, and
``scripts/install-runtime-deps.sh`` against a fake check script and a fake
``uv`` that records its arguments. No network, no model download.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PLUGIN_DIR = Path(__file__).resolve().parent.parent
CHECKER = PLUGIN_DIR / "scripts" / "check-runtime.py"
INSTALLER = PLUGIN_DIR / "scripts" / "install-runtime-deps.sh"

FAKE_FASTEMBED = """
class TextEmbedding:
    def __init__(self, model_name):
        self.model_name = model_name

    def embed(self, texts):
        for _ in texts:
            yield [{value}] * {dimensions}
"""


def _run_checker(tmp_path, source):
    package = tmp_path / "fake" / "fastembed"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(source)
    env = {**os.environ, "PYTHONPATH": str(package.parent)}
    return subprocess.run([sys.executable, str(CHECKER)], env=env,
                          capture_output=True, text=True, timeout=60)


def test_check_passes_on_a_finite_384_dimensional_embedding(tmp_path):
    result = _run_checker(tmp_path, FAKE_FASTEMBED.format(value="0.25", dimensions=384))
    assert result.returncode == 0, result.stderr
    assert "check OK" in result.stdout and "dimensions=384" in result.stdout


@pytest.mark.parametrize("value,dimensions", [("0.25", 12), ("float('nan')", 384)])
def test_check_fails_closed_on_a_bad_embedding(tmp_path, value, dimensions):
    result = _run_checker(tmp_path, FAKE_FASTEMBED.format(value=value, dimensions=dimensions))
    assert result.returncode == 1
    assert "check FAILED" in result.stderr


def test_check_fails_closed_without_fastembed(tmp_path):
    result = _run_checker(tmp_path, "raise ImportError('fastembed is not installed')")
    assert result.returncode == 1
    assert "check FAILED: ImportError" in result.stderr


# -- installer ------------------------------------------------------------------

FAKE_CHECK = """
import pathlib, sys
sys.exit(0 if pathlib.Path({marker!r}).exists() else 1)
"""

FAKE_UV = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> {log}
if [[ " $* " == *" --offline "* && -n "${{FAKE_UV_OFFLINE_FAILS:-}}" ]]; then
  exit 1
fi
if [[ -z "${{FAKE_UV_INSTALL_BROKEN:-}}" ]]; then
  touch {marker}
fi
"""


def _installer(tmp_path, *, healthy=False, offline_fails=False, broken=False):
    marker = tmp_path / "installed"
    log = tmp_path / "uv-calls.log"
    if healthy:
        marker.touch()
    check = tmp_path / "check.py"
    check.write_text(FAKE_CHECK.format(marker=str(marker)))
    uv = tmp_path / "uv"
    uv.write_text(FAKE_UV.format(log=log, marker=marker))
    uv.chmod(0o755)
    env = {**os.environ, "UV_BIN": str(uv), "HAM_RUNTIME_CHECK": str(check)}
    if offline_fails:
        env["FAKE_UV_OFFLINE_FAILS"] = "1"
    if broken:
        env["FAKE_UV_INSTALL_BROKEN"] = "1"
    result = subprocess.run(["bash", str(INSTALLER), sys.executable], env=env,
                            capture_output=True, text=True, timeout=60)
    calls = log.read_text().splitlines() if log.exists() else []
    return result, calls


needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@needs_bash
def test_installer_leaves_a_healthy_runtime_untouched(tmp_path):
    result, calls = _installer(tmp_path, healthy=True)
    assert result.returncode == 0, result.stderr
    assert calls == []


@needs_bash
def test_installer_prefers_the_local_uv_cache(tmp_path):
    result, calls = _installer(tmp_path)
    assert result.returncode == 0, result.stderr
    assert len(calls) == 1
    assert calls[0].startswith("pip install --offline ")
    assert calls[0].endswith(str(PLUGIN_DIR / "runtime-requirements.txt"))


@needs_bash
def test_installer_falls_back_to_the_index_when_the_cache_cannot_satisfy(tmp_path):
    result, calls = _installer(tmp_path, offline_fails=True)
    assert result.returncode == 0, result.stderr
    assert len(calls) == 2
    assert "--offline" in calls[0].split() and "--offline" not in calls[1].split()


@needs_bash
def test_installer_fails_when_the_runtime_is_still_unusable(tmp_path):
    result, calls = _installer(tmp_path, broken=True)
    assert result.returncode != 0
    assert len(calls) == 1
