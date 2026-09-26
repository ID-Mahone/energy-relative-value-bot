"""Operational safety: dashboard imports, code-version drift detection, research warnings."""

from __future__ import annotations

import ast
import importlib
import warnings
from pathlib import Path

from src.monitoring.code_version import CodeVersionStatus, code_version_status, read_git_commit

REPO_ROOT = Path(__file__).resolve().parents[1]
SHA_A = "a" * 40
SHA_B = "b" * 40


def test_every_src_name_imported_by_the_dashboard_exists() -> None:
    """Regression guard for 'cannot import name ... from src.*' in app.py (incl. guarded imports)."""
    tree = ast.parse((REPO_ROOT / "app.py").read_text(encoding="utf-8"))
    checked = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src."):
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), f"{node.module} has no attribute {alias.name!r}"
                checked += 1
    assert checked >= 10


def _fake_repo(root: Path, head: str, refs: dict[str, str] | None = None, packed: str | None = None) -> Path:
    git = root / ".git"
    git.mkdir(parents=True)
    (git / "HEAD").write_text(head + "\n", encoding="utf-8")
    for ref, sha in (refs or {}).items():
        ref_path = git / ref
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        ref_path.write_text(sha + "\n", encoding="utf-8")
    if packed is not None:
        (git / "packed-refs").write_text(packed, encoding="utf-8")
    return root


def test_read_git_commit_handles_loose_packed_detached_and_missing(tmp_path: Path) -> None:
    branch = "refs/heads/refactor/decay-stop-risk-engine"
    loose = _fake_repo(tmp_path / "loose", f"ref: {branch}", refs={branch: SHA_A})
    assert read_git_commit(loose) == SHA_A

    packed = _fake_repo(tmp_path / "packed", f"ref: {branch}",
                        packed=f"# pack-refs with: peeled fully-peeled sorted\n{SHA_B} {branch}\n^{SHA_A}\n")
    assert read_git_commit(packed) == SHA_B

    detached = _fake_repo(tmp_path / "detached", SHA_A)
    assert read_git_commit(detached) == SHA_A

    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / ".git").write_text(f"gitdir: {loose / '.git'}\n", encoding="utf-8")
    assert read_git_commit(worktree) == SHA_A

    assert read_git_commit(tmp_path / "no-repo") is None


def test_code_version_status_flags_drift_after_pull(tmp_path: Path) -> None:
    branch = "refs/heads/main"
    repo = _fake_repo(tmp_path / "repo", f"ref: {branch}", refs={branch: SHA_A})
    assert not code_version_status(repo, process_commit=SHA_A).drifted
    (repo / ".git" / branch).write_text(SHA_B + "\n", encoding="utf-8")   # git pull while running
    status = code_version_status(repo, process_commit=SHA_A)
    assert status.drifted and "aaaaaaa" in status.describe() and "bbbbbbb" in status.describe()
    assert not CodeVersionStatus(None, SHA_B).drifted                        # unknown ≠ drift


def test_health_report_contains_code_version(tmp_path: Path) -> None:
    from src.monitoring.health import SystemHealthService

    report = SystemHealthService(db_path=tmp_path / "missing.duckdb").build_report()
    assert "*Code:*" in report


def test_adf_future_warning_is_silenced(monkeypatch) -> None:
    import numpy as np
    import pandas as pd

    import src.research.walk_forward_decay_stop as wf

    def noisy_adfuller(x, **kwargs):
        warnings.warn("adfuller currently returns a plain tuple", FutureWarning, stacklevel=2)
        return (-3.5, 0.0123, 1, len(x) - 2)

    monkeypatch.setattr(wf, "adfuller", noisy_adfuller)
    series = pd.Series(np.random.default_rng(1).normal(size=200))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert wf._adf_pvalue(series) == 0.0123
    assert not [w for w in caught if issubclass(w.category, FutureWarning)]
