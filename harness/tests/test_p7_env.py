"""harness/p7_env.py: lock files are current, the launcher installs them, the cluster config points at one environment."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "harness"))
import p7_env  # noqa: E402
import harness.study_run as study_run  # noqa: E402
from harness.p7_cluster import restricted_config  # noqa: E402


def test_lock_files_are_current_and_fully_pinned_base():
    for c in p7_env.CASES:
        assert (p7_env.OUT / f"{c}.txt").read_text() == p7_env.lock_text(c), f"run python harness/p7_env.py ({c})"
    assert sum("==" in r for r in p7_env.BASE) == len(p7_env.BASE) - 1          # pyyaml alone is unpinned
    assert "clawpack==5.14.0" in p7_env.requirements("shallow-water")


def test_launcher_installs_the_lock_for_corpus_cases_only():
    a = study_run.build_agent_command("concrete", "bare", "m", None, phase5=True, phase7=True)
    assert "uv pip install -q -r {workspace}/harness/p7_env/concrete.txt; python {workspace}/harness/harness.py" in a
    assert a.count("{") == a.count("{workspace}")
    b = study_run.build_agent_command("branin-surrogate", "bare", "m", None, phase5=True, phase7=True)
    assert "p7_env" not in b
    assert "p7_env" not in study_run.build_agent_command("concrete", "bare", "m", None, phase5=True)


def test_verify_reports_missing_and_wrong(monkeypatch):
    from importlib import metadata
    monkeypatch.setattr(metadata, "version", lambda n: {"numpy": "2.5.5", "scipy": "1.0"}.get(n) or (_ for _ in ()).throw(metadata.PackageNotFoundError(n)))
    r = p7_env.verify("concrete")
    assert not r["ok"] and "scipy 1.0, pinned 1.18.1" in r["problems"] and "jax not installed" in r["problems"]
    assert not any(p.startswith("numpy") for p in r["problems"])
    try:
        p7_env.preflight("concrete")
        raise AssertionError("preflight should raise")
    except RuntimeError as e:
        assert "differs" in str(e)


def test_cluster_config_uses_the_one_environment():
    prof = lambda env: {"setup_commands": [f"conda activate {env}"], "remote_root": "/r", "python_command": "python3.9"}
    cfg = {"profiles": {"gautschi-cpu": prof("fenics"), "gautschi-gpu": prof("codex-ml"), "bell-gpu": prof("x")},
           "execution": {"auto_package_repair": {"enabled": True}}}
    out = restricted_config(cfg)
    for name in ("gautschi-cpu", "gautschi-gpu"):
        setup = " ".join(out["profiles"][name]["setup_commands"])
        assert p7_env.CLUSTER_ENV + "/bin" in setup and "conda" not in setup
    assert out["execution"]["auto_package_repair"]["enabled"] is False
    assert cfg["execution"]["auto_package_repair"]["enabled"] is True          # the host's own config is not touched


def test_prompt_block_same_for_every_arm_and_names_the_cluster_only_with_one():
    a = p7_env.prompt_block("kuramoto-sivashinsky", cluster=True)
    assert "exponax 0.2.1" in a and p7_env.CLUSTER_ENV in a
    assert p7_env.CLUSTER_ENV not in p7_env.prompt_block("kuramoto-sivashinsky", cluster=False)


def test_source_only_packages_come_from_a_committed_wheel():
    """The capsule sandbox cannot compile Fortran (2026-11-23): clawpack installs from harness/p7_env/wheels, never built."""
    cmd = p7_env.provision_command("shallow-water")
    assert cmd == ("uv pip install -q --find-links {workspace}/harness/p7_env/wheels --only-binary clawpack"
                   " -r {workspace}/harness/p7_env/shallow-water.txt")
    assert cmd.count("{") == 2 and "--find-links" not in p7_env.provision_command("kuramoto-sivashinsky")
    for case, pkgs in p7_env.PREBUILT.items():
        pins = dict(r.split("==") for r in p7_env.requirements(case) if "==" in r)
        for p in pkgs:
            assert list((p7_env.OUT / "wheels").glob(f"{p}-{pins[p]}-cp312-*.whl")), f"no wheel for {p} {pins[p]}"


def test_beams2d_gets_a_layer_and_no_other_case_changes():
    """The Beams2D cluster profiles activate the layered environment; every other case keeps the base, word for word."""
    cfg = {"profiles": {"gautschi-cpu": {}, "gautschi-gpu": {}}, "execution": {"auto_package_repair": {"enabled": True}}}
    layer = p7_env.CLUSTER_LAYER["beams2d"]
    out = restricted_config(cfg, "beams2d")
    for prof in out["profiles"].values():
        assert f"export PATH={layer}/bin:$PATH" in prof["setup_commands"]
    assert layer in p7_env.prompt_block("beams2d", cluster=True)
    base = restricted_config(cfg)
    for case in p7_env.CASES:
        if case in p7_env.CLUSTER_LAYER:
            continue
        assert restricted_config(cfg, case) == base
        block = p7_env.prompt_block(case, cluster=True)
        assert p7_env.CLUSTER_ENV + "`, the same for every run" in block and "{" not in block and layer not in block
    pins = (p7_env.OUT / "cluster" / "beams2d.txt").read_text()
    assert "engibench==0.2.0" in pins and "cvxopt==1.3.3" in pins and "numpy" not in pins.split("\n", 4)[4]
