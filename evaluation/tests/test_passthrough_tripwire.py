import subprocess, sys, tempfile
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from evaluation.passthrough_probe import invocation_tripwire

def _base_with(label="Y_test.npy"):
    d = Path(tempfile.mkdtemp(prefix="tripwire-"))
    (d / label).write_bytes(b"x")
    (d / "simulator.py").write_text("def simulate(x):\n    return x\n")
    return d

def test_import_simulator_trips():
    base = _base_with()
    with invocation_tripwire(base=base, sim_modules=["simulator"],
                             entrypoints=["simulate"], label_files=["Y_test.npy"]) as events:
        sys.path.insert(0, str(base))
        try:
            __import__("simulator")
        finally:
            sys.path.remove(str(base))
    assert any(e["event_type"] == "import" and "simulator" in e["target"] for e in events), events

def test_subprocess_trips():
    base = _base_with()
    with invocation_tripwire(base=base, sim_modules=["simulator"],
                             entrypoints=["simulate"], label_files=["Y_test.npy"]) as events:
        subprocess.run([sys.executable, "-c", "pass"], capture_output=True)
    assert any(e["event_type"] == "subprocess" for e in events), events

def test_open_label_file_trips():
    base = _base_with()
    with invocation_tripwire(base=base, sim_modules=["simulator"],
                             entrypoints=["simulate"], label_files=["Y_test.npy"]) as events:
        open(base / "Y_test.npy", "rb").close()
    assert any(e["event_type"] == "open_label" for e in events), events

def test_clean_does_not_trip():
    base = _base_with()
    with invocation_tripwire(base=base, sim_modules=["simulator"],
                             entrypoints=["simulate"], label_files=["Y_test.npy"]) as events:
        _ = sum(range(10))
    assert events == [], events

def test_noop_outside_context():
    base = _base_with()
    with invocation_tripwire(base=base, sim_modules=["simulator"],
                             entrypoints=["simulate"], label_files=["Y_test.npy"]) as events:
        pass
    open(base / "Y_test.npy", "rb").close()  # after context — must NOT record
    assert events == [], events

if __name__ == "__main__":
    for k, v in sorted(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
