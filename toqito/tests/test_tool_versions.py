"""Tests for consistency between development tool versions."""

import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_pre_commit_ruff_version_matches_pyproject():
    """Check that pre-commit uses the Ruff version pinned in pyproject.toml."""
    with (REPO_ROOT / "pyproject.toml").open("rb") as file:
        pyproject = tomllib.load(file)

    ruff_version = next(
        dep.removeprefix("ruff==") for dep in pyproject["dependency-groups"]["lint"] if dep.startswith("ruff==")
    )

    lines = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8").splitlines()

    repo_index = next(
        i for i, line in enumerate(lines) if line.strip() == "- repo: https://github.com/astral-sh/ruff-pre-commit"
    )

    revision = ""
    for line in lines[repo_index + 1 :]:
        stripped = line.strip()

        if stripped.startswith("- repo:"):
            break

        if stripped.startswith("rev:"):
            revision = stripped.split(":", 1)[1].split("#", 1)[0].strip().strip("\"'")
            break

    assert revision, "Ruff revision not found in .pre-commit-config.yaml."

    expected_revision = f"v{ruff_version}"
    assert revision == expected_revision, "Ruff version in .pre-commit-config.yaml does not match pyproject.toml."
