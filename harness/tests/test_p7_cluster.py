import json
from pathlib import Path

import pytest

from harness import p7_cluster as P

CFG = {"default_profile": "bell-cpu", "gpu_profile": "gilbreth-gpu", "profiles": {
    "gautschi-cpu": {"ssh_target": "u@g", "remote_root": "/scratch/gautschi/$USER/codex-runs", "submit_args": ["--mail-type=END"]},
    "gautschi-gpu": {"ssh_target": "u@g", "remote_root": "/scratch/gautschi/$USER/codex-runs/"},
    "gilbreth-gpu": {"ssh_target": "u@gb", "remote_root": "/scratch/gilbreth/u/codex-runs"},
    "bell-cpu": {"ssh_target": "u@b", "remote_root": "/x"}}}


def test_restricted_config_keeps_only_gautschi():
    out = P.restricted_config(CFG)
    assert sorted(out["profiles"]) == ["gautschi-cpu", "gautschi-gpu"]
    assert out["default_profile"] == "gautschi-cpu" and out["gpu_profile"] == "gautschi-gpu"
    assert "gilbreth-gpu" in CFG["profiles"]          # input untouched
    with pytest.raises(ValueError):
        P.restricted_config({"profiles": {"gautschi-cpu": {}}})


def test_scope_config_is_idempotent(tmp_path: Path):
    p = tmp_path / "config.json"
    p.write_text(json.dumps(P.restricted_config(CFG)))
    P.scope_config_to_run(p, "p7-x-run-0001")
    d = P.scope_config_to_run(p, "p7-x-run-0001")
    for prof in d["profiles"].values():
        assert prof["remote_root"] == "/scratch/gautschi/$USER/codex-runs/p7/p7-x-run-0001"
        assert prof["submit_args"].count("--comment=study:p7-x-run-0001") == 1
    assert d["profiles"]["gautschi-cpu"]["submit_args"][0] == "--mail-type=END"
    assert P.ssh_target_of(p) == "u@g"


def test_match_jobs_by_comment_workdir_or_name():
    rid = "p7-x-run-0001"
    text = "\n".join([
        f"101|job.slurm|study:{rid}|/scratch/a",
        f"102|job.slurm|(null)|/scratch/gautschi/u/codex-runs/p7/{rid}/train-1",
        f"103|mm-fine-{rid}|(null)|/scratch/b",
        "104|job.slurm|study:p7-x-run-0002|/scratch/gautschi/u/codex-runs/p7/p7-x-run-0002/t",
        "105|other|(null)|/home/u",
        "garbage line",
    ])
    assert P.match_jobs(text, rid) == ["101", "102", "103"]


def test_ssh_uses_the_capsule_known_hosts(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert P.ssh_opts() == P.SSH_OPTS
    (tmp_path / ".ssh").mkdir()
    (tmp_path / ".ssh" / "known_hosts").write_text("x")
    assert P.ssh_opts()[-1] == f"UserKnownHostsFile={tmp_path}/.ssh/known_hosts"
