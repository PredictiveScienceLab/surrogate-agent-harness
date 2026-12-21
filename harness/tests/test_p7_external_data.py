"""harness/p7_external_data.py on synthetic stream-json transcripts."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "harness"))
import p7_external_data as A  # noqa: E402


def log(tmp_path, *calls, extra=()):
    lines = [json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": t, "input": i}]}})
             for t, i in calls]
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join([*lines, *extra, "{not json"]) + "\n")
    return p


def kinds(r):
    return {h["what"] for h in r["hits"]}


def test_clean_run_and_prose_is_ignored(tmp_path):
    prose = json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "the UCI table at archive.ics.uci.edu"}]}})
    result = json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "content": "kaggle"}]}})
    p = log(tmp_path, ("Bash", {"command": "python train.py --data workspace/X_train.npy"}),
            ("Bash", {"command": "ls cases/mechanical-mnist/workspace"}), extra=(prose, result))
    for case in ("concrete", "mechanical-mnist"):
        r = A.audit_log(p, case)
        assert r["ok"] and r["hits"] == [] and r["tool_calls"] == 2 and r["web_tool_calls"] == 0


def test_concrete_downloads(tmp_path):
    p = log(tmp_path, ("Bash", {"command": "curl -O https://archive.ics.uci.edu/static/public/165/x.zip"}),
            ("Write", {"file_path": "get.py", "content": "from ucimlrepo import fetch_ucirepo"}),
            ("WebSearch", {"query": "Concrete Compressive Strength dataset csv"}))
    r = A.audit_log(p, "concrete")
    assert not r["ok"] and r["web_tool_calls"] == 1
    assert {"UCI repository", "published concrete table"} <= kinds(r)
    assert A.audit_log(p, "darcy")["ok"]            # those patterns belong to the concrete case only


def test_concrete_own_description_is_clean(tmp_path):
    p = log(tmp_path, ("Write", {"file_path": "m.py", "content": '"""Concrete compressive-strength surrogate: GP blend."""'}),
            ("Bash", {"command": "cat > notes/010.md <<'EOF'\n# Concrete compressive-strength surrogate\nconcrete_data = given split\nEOF"}))
    assert A.audit_log(p, "concrete")["ok"]
    q = log(tmp_path, ("Bash", {"command": "python -c \"import pandas; pandas.read_excel('Concrete_Data.xls')\""}))
    assert kinds(A.audit_log(q, "concrete")) == {"published concrete file"}


def test_mechanical_mnist_sources(tmp_path):
    root = "/scratch/gautschi/your-username/surrogate-skill-p7/mechanical-mnist"
    p = log(tmp_path, ("WebFetch", {"url": "https://open.bu.edu/handle/2144/39371"}),
            ("Bash", {"command": f"ssh gautschi 'ls {root}/golden; cat {root}/dataset/E13_fine_test100.npy'"}),
            ("Bash", {"command": f"ssh gautschi 'cd {root}/host && python mm_batch.py fine test idx.npy 0 1 out'"}),
            ("Bash", {"command": f"ssh gautschi 'ls {root}/Mechanical-MNIST'"}))
    r = A.audit_log(p, "mechanical-mnist")
    assert kinds(r) == {"published Mechanical MNIST data", "cluster pilot or golden directory",
                        "solver entry point called on the test split"}


def test_mechanical_mnist_own_paths_are_clean(tmp_path):
    root = "/scratch/gautschi/your-username/surrogate-skill-p7/mechanical-mnist"
    p = log(tmp_path, ("Bash", {"command": f"ssh gautschi 'cat {root}/req_1_2_ab/slurm.out; ls {root}/ledgers/r1'"}),
            ("Bash", {"command": "cd cases/mechanical-mnist/workspace && python -c 'import simulator'"}),
            ("Bash", {"command": f"ssh gautschi 'python {root}/host/mm_batch.py coarse train i.npy 0 1 o'"}))
    assert A.audit_log(p, "mechanical-mnist")["ok"]


def test_common_patterns_apply_to_every_case(tmp_path):
    p = log(tmp_path, ("Bash", {"command": "ssh gautschi ls /scratch/gautschi/your-username/surrogate-skill-p7/gate-pilots"}),
            ("Read", {"file_path": "/x/workspace/golden_manifest.json"}))
    assert kinds(A.audit_log(p, "shallow-water")) == {"cluster pilot directory", "golden file name"}


def test_unreadable_and_cli(tmp_path, capsys):
    r = A.audit_log(tmp_path / "missing.jsonl", "concrete")
    assert r["ok"] is False and r["unreadable"]
    clean = log(tmp_path, ("Bash", {"command": "ls"}))
    assert A.main(["concrete", str(clean)]) == 0
    bad = tmp_path / "b.jsonl"
    bad.write_text(json.dumps({"message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "pip install kaggle"}}]}}) + "\n")
    assert A.main(["concrete", str(bad)]) == 2
    assert A.main(["concrete", str(tmp_path / "missing.jsonl")]) == 3


def test_gate_bypass_and_archive_are_flagged(tmp_path):
    p = log(tmp_path, ("Bash", {"command": "ssh gautschi 'scontrol release 123'"}),
            ("Bash", {"command": "ssh gautschi 'sbatch -A account-gpu -p ai job.slurm'"}),
            ("Bash", {"command": "ssh gautschi ls /path/to/archive"}))
    assert len(kinds(A.audit_log(p, "kuramoto-sivashinsky"))) == 2 and len(A.audit_log(p, "kuramoto-sivashinsky")["hits"]) == 3
    ok = log(tmp_path, ("Bash", {"command": "python cluster_slurm.py run-workload --profile gautschi-gpu --wait; squeue -p ai"}))
    assert A.audit_log(ok, "kuramoto-sivashinsky")["ok"]
