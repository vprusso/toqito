"""Tests for consistency between development tool versions."""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_pre_commit_ruff_version_matches_pyproject():
    """The ruff hook in the pre-commit configuration runs the version pinned in pyproject.toml."""
    pinned = re.findall(r'"ruff==([^"]+)"', (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    config = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    hook = re.search(r"/ruff-pre-commit\n(?:\s*#.*\n)*\s*rev: v(\S+)", config)
    assert set(pinned) == {hook[1]}
