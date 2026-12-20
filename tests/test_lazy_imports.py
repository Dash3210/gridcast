"""Regression tests for lazy native model imports."""

from __future__ import annotations

import subprocess
import sys


def test_models_and_scoreboard_import_without_loading_lightgbm() -> None:
    """Baseline-only commands must not load the native LightGBM runtime."""
    script = """
import sys

class BlockLightGBM:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "lightgbm" or fullname.startswith("lightgbm."):
            raise AssertionError(f"eager import of {fullname}")
        return None

sys.meta_path.insert(0, BlockLightGBM())
import gridcast.models
import gridcast.scoreboard
assert "lightgbm" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
