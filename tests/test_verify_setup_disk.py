"""Preflight disk checks: separate results/HF-cache checks and env overrides."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_verify_setup():
    path = REPO_ROOT / "scripts" / "verify_setup.py"
    spec = importlib.util.spec_from_file_location("qprobe_verify_setup", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def verify_setup():
    return _load_verify_setup()


def test_hf_cache_dir_defaults_to_tmp_on_kaggle(verify_setup, monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setattr(verify_setup, "_is_kaggle", lambda: True)
    assert verify_setup.hf_cache_dir() == Path("/tmp/hf_cache")


def test_hf_cache_dir_prefers_env_over_kaggle_default(verify_setup, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setattr(verify_setup, "_is_kaggle", lambda: True)
    assert verify_setup.hf_cache_dir() == tmp_path / "hf"


def test_hf_cache_dir_uses_hub_cache_when_hf_home_unset(verify_setup, monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(verify_setup, "_is_kaggle", lambda: False)
    assert verify_setup.hf_cache_dir() == tmp_path / "hub"


def test_ensure_hf_home_default_sets_tmp_only_on_kaggle(verify_setup, monkeypatch):
    with monkeypatch.context() as patch:
        patch.delenv("HF_HOME", raising=False)
        patch.setattr(verify_setup, "_is_kaggle", lambda: True)
        assert verify_setup.ensure_hf_home_default() == "/tmp/hf_cache"
        assert os.environ["HF_HOME"] == "/tmp/hf_cache"

    with monkeypatch.context() as patch:
        patch.delenv("HF_HOME", raising=False)
        patch.setattr(verify_setup, "_is_kaggle", lambda: False)
        assert verify_setup.ensure_hf_home_default() is None
        assert "HF_HOME" not in os.environ


def test_results_and_hf_cache_are_checked_separately(verify_setup, monkeypatch):
    monkeypatch.setenv("QPROBE_MIN_RESULTS_GB", "0")
    monkeypatch.setenv("QPROBE_MIN_HF_CACHE_GB", "0")
    results_status, results_detail = verify_setup.check_results_disk()
    cache_status, cache_detail = verify_setup.check_hf_cache_disk()
    assert results_status == "PASS"
    assert cache_status == "PASS"
    assert "need 0" in results_detail
    assert "need 0" in cache_detail


def test_min_gb_env_override_is_enforced(verify_setup, monkeypatch):
    monkeypatch.setenv("QPROBE_MIN_RESULTS_GB", "999999999")
    status, detail = verify_setup.check_results_disk()
    assert status == "FAIL"
    assert "need 999999999" in detail

    monkeypatch.setenv("QPROBE_MIN_HF_CACHE_GB", "999999999")
    status, detail = verify_setup.check_hf_cache_disk()
    assert status == "FAIL"
    assert "need 999999999" in detail


def test_invalid_min_gb_env_raises_clear_error(verify_setup, monkeypatch):
    monkeypatch.setenv("QPROBE_MIN_HF_CACHE_GB", "lots")
    with pytest.raises(ValueError, match="QPROBE_MIN_HF_CACHE_GB"):
        verify_setup.check_hf_cache_disk()
    monkeypatch.setenv("QPROBE_MIN_RESULTS_GB", "-1")
    with pytest.raises(ValueError, match="QPROBE_MIN_RESULTS_GB"):
        verify_setup.check_results_disk()


def test_run_checks_reports_both_disk_checks(verify_setup, monkeypatch):
    monkeypatch.setenv("QPROBE_MIN_RESULTS_GB", "0")
    monkeypatch.setenv("QPROBE_MIN_HF_CACHE_GB", "0")

    monkeypatch.setattr(verify_setup, "check_imports", lambda: ("PASS", "test"))
    monkeypatch.setattr(verify_setup, "check_qprobe_import", lambda: ("PASS", "test"))
    monkeypatch.setattr(verify_setup, "check_gpus", lambda require_gpu: ("PASS", "test"))
    monkeypatch.setattr(verify_setup, "check_fp16_forward", lambda: ("PASS", "test"))
    monkeypatch.setattr(verify_setup, "check_model_ids", lambda: ("PASS", "test"))
    monkeypatch.setattr(verify_setup, "check_datasets", lambda: ("PASS", "test"))
    monkeypatch.setattr(verify_setup, "check_notebooks", lambda: ("PASS", "test"))

    results = dict((name, status) for name, status, _ in verify_setup.run_checks(kaggle=False))
    assert results["disk results"] == "PASS"
    assert results["disk hf cache"] == "PASS"
