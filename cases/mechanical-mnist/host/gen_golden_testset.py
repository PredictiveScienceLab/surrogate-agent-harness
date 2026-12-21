"""Golden test set for mechanical-mnist: 200 FINE-solved MNIST test-split bitmaps. HOST-ONLY (not in the capsule workspace:
it names the seed that selects the test bitmaps). The solves go through the metered entry point under run id `golden`
(cap 200, ledger $MM_ROOT/ledgers/golden/fine.jsonl).

Indices: RandomState(7002).permutation(10000)[100:300] (the first 100 are the pilot test set, kept disjoint).
  python host/gen_golden_testset.py submit            -> uploads idx, sbatch (20 workers x 10 solves, ~13 min), prints the job id
  python host/gen_golden_testset.py fetch OUT_DIR     -> copies npz + X_test_all.npy to OUT_DIR
  python host/gen_golden_testset.py merge OUT_DIR X_test.npy Y_test.npy golden_manifest.json
X_test is (200, 784) uint8 raw pixels, Y_test is (200,) float64: strain energy at load step 12 (column 12 of energy13, step 0 subtracted),
fine model. Needs host/deploy.sh to have been run."""
import sys, glob, json, hashlib, subprocess, shlex, tempfile, os
import numpy as np

ROOT = os.environ.get("MM_ROOT", "/scratch/gautschi/your-username/surrogate-skill-p7/mechanical-mnist")
SSH = shlex.split(os.environ.get("MM_SSH_ARGS", "-o BatchMode=yes -o ConnectTimeout=15 -o RemoteCommand=none -o RequestTTY=no gautschi"))
HOST, OPTS = SSH[-1], SSH[:-1]
ACCT, PART, W = os.environ.get("MM_ACCOUNT", "account-cpu"), os.environ.get("MM_PARTITION", "cpu"), 20
GDIR = f"{ROOT}/golden"
sha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def golden_idx():
    return np.random.RandomState(7002).permutation(10000)[100:300]


# ---- 2026-11-22: the full MNIST test split (10,000 bitmaps), as the literature grades it (note 219). The 200 above are reused;
# the other 9,800 are charged to run id `golden10k` (cap 9,800 in mm_meter.RESERVED_CAPS) in NJ jobs of W10 workers.
#   python host/gen_golden_testset.py submit10k          -> NJ sbatch jobs (about 2.2 h each), prints the job ids
#   python host/gen_golden_testset.py fetch10k OUT_DIR   -> copies every npz (new and the 200) + X_test_all.npy
#   python host/gen_golden_testset.py merge10k OUT_DIR X_test.npy Y_test.npy golden_manifest.json summary_psi_test_all.txt
G10, NJ, W10 = f"{ROOT}/golden10k", 8, 16      # 128 cores; about 77 solves per worker at about 100 s each


# Test-split bitmaps whose own fine solve reports status ok but has a NaN energy at load step 12 (found at merge,
# 2026-11-24; not re-solved). Their label is the published one: column 12 of summary_psi_test_all.txt in
# FEA_psi_results.zip, https://open.bu.edu/handle/2144/38693. merge10k refuses if the set of such solves is not exactly
# this, if the file's hash differs, or if the file and our solves disagree anywhere else by more than PUB_RTOL.
FROM_PUBLISHED10K = {1110: "own fine solve returned NaN at load step 12; label is the published value"}
PUB_SHA256 = "890d2a0fad091c5a27ccc6895bce571b538885ec661be1e0c2e3df7bf0345552"
PUB_RTOL = 1e-6


def rest_idx():
    return np.setdiff1d(np.arange(10000), golden_idx())


def collect(out):
    got = {}
    for f in sorted(glob.glob(f"{out}/**/fine_test_w*.npz", recursive=True)):
        z = np.load(f)
        for i, e, s in zip(z["idx"], z["energy13"], z["status"]):
            assert str(s) == "ok", (f, int(i), str(s))
            assert int(i) not in got, ("solved twice", int(i))
            got[int(i)] = e
    return got


cmd = sys.argv[1]
if cmd == "submit10k":
    rest = rest_idx(); assert len(rest) == 9800
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["ssh", *SSH, " && ".join(f"mkdir -p {G10}/c{j}" for j in range(NJ))], check=True)
        for j in range(NJ):
            np.save(f"{td}/idx_c{j}.npy", rest[j::NJ])
            subprocess.run(["scp", "-q", *OPTS, f"{td}/idx_c{j}.npy", f"{HOST}:{G10}/c{j}/idx.npy"], check=True)
    for j in range(NJ):
        d = f"{G10}/c{j}"
        script = (f"#!/bin/bash -l\nmodule load conda/2025.09; eval \"$(conda shell.bash hook)\"; conda activate {ROOT}/env-fenics2019\n"
                  f"cd {ROOT}/host; export OMP_NUM_THREADS=1 MM_ROOT={ROOT} MM_RUN_ID=golden10k\npids=\"\"\n"
                  f"for k in $(seq 0 {W10-1}); do DIJITSO_CACHE_DIR={d}/dj$k python mm_batch.py fine test {d}/idx.npy $k {W10} {d} "
                  f"> {d}/w$k.log 2>&1 & pids=\"$pids $!\"; done\nrc=0; for p in $pids; do wait $p || rc=$?; done; exit $rc\n")
        r = subprocess.run(["ssh", *SSH, f"cat > {d}/job.sh <<'EOS'\n{script}EOS\nsbatch --parsable -A {ACCT} -p {PART} --job-name=mm-fine-golden10k "
                            f"--comment=mm:golden10k -n 1 -c {W10} -t 04:00:00 -o {d}/slurm.out {d}/job.sh"], capture_output=True, text=True)
        print(j, r.stdout.strip(), r.stderr.strip())
elif cmd == "fetch10k":
    out = sys.argv[2]
    for j in range(NJ):
        os.makedirs(f"{out}/c{j}", exist_ok=True)
        subprocess.run(["scp", "-q", *OPTS, f"{HOST}:{G10}/c{j}/fine_test_w*.npz", f"{out}/c{j}/"], check=True)
    os.makedirs(f"{out}/g200", exist_ok=True)
    subprocess.run(["scp", "-q", *OPTS, f"{HOST}:{GDIR}/fine_test_w*.npz", f"{out}/g200/"], check=True)
    subprocess.run(["scp", "-q", *OPTS, f"{HOST}:{ROOT}/data/X_test_all.npy", out], check=True)
elif cmd == "merge10k":
    out, xo, yo, mo, pubf = sys.argv[2:7]
    got = collect(out)
    assert set(got) == set(range(10000)), f"have {len(got)} of 10000 solves"
    Xall = np.load(f"{out}/X_test_all.npy")
    assert Xall.shape == (10000, 784) and (Xall == np.round(Xall)).all() and Xall.min() >= 0 and Xall.max() <= 255
    Yall = np.array([got[i][12] for i in range(10000)], dtype=np.float64)
    bad = sorted(int(i) for i in np.flatnonzero(~np.isfinite(Yall)))
    assert bad == sorted(FROM_PUBLISHED10K), f"solves without a finite final energy {bad} differ from the recorded list {sorted(FROM_PUBLISHED10K)}"
    assert hashlib.sha256(open(pubf, "rb").read()).hexdigest() == PUB_SHA256, "published summary file is not the recorded one"
    pub = np.loadtxt(pubf)
    assert pub.shape == (10000, 13) and np.isfinite(pub).all()
    own = np.isfinite(Yall)
    rel = np.abs(pub[own, 12] - Yall[own]) / np.abs(Yall[own])
    assert rel.max() < PUB_RTOL, f"published energies differ from our fine solves by up to {rel.max():.3e}"
    for i in FROM_PUBLISHED10K:          # our own solve must agree with the published row on load steps 6 to 11
        e = np.asarray(got[i], dtype=np.float64)[6:12]      # (earlier steps differ by up to 1e-1 for every bitmap:
        assert np.isfinite(e).all() and (np.abs(e - pub[i, 6:12]) / np.abs(pub[i, 6:12])).max() < PUB_RTOL, i   # small energies)
        Yall[i] = pub[i, 12]
    X = Xall.astype(np.uint8); Y = Yall
    print(json.dumps({"published_vs_own_max_rel": float(rel.max()), "from_published": sorted(FROM_PUBLISHED10K)}))
    assert np.isfinite(Y).all() and (Y > 0).all()
    np.save(xo, X); np.save(yo, Y)
    man = {"case": "mechanical-mnist",
           "generator": "host/gen_golden_testset.py submit10k/fetch10k/merge10k (fine solves through host/mm_batch.py; run ids golden (200) and golden10k (9,800))",
           "params": {"split": "MNIST test", "index_rule": "all 10,000 bitmaps of the MNIST test split, in dataset order", "fidelity": "fine",
                      "from_published": {str(k): v for k, v in FROM_PUBLISHED10K.items()},
                      "published_sha256": PUB_SHA256, "published_rtol": PUB_RTOL},
           "shapes": {"X": list(X.shape), "Y": list(Y.shape)}, "dtype": {"X": "uint8", "Y": "float64"},
           "target": "strain energy at load step 12 (column 12 of the 13-step table, step 0 subtracted), fine model",
           "note": "the literature grades on this full split (note 219). Until 2026-11-22 the set was the 200 bitmaps "
                   "RandomState(7002).permutation(10000)[100:300]; those solves are reused here. The published dataset holds the same energies.",
           "sha256": {"X_test": sha(X), "Y_test": sha(Y)},
           "sha256_basis": "hashlib.sha256 of np.ascontiguousarray(array).tobytes()"}
    json.dump(man, open(mo, "w"), indent=2)
    print(json.dumps(man["sha256"]), "Y range", Y.min(), Y.max(), "mean", Y.mean())
elif cmd == "submit":
    idx = golden_idx()
    with tempfile.TemporaryDirectory() as td:
        np.save(f"{td}/idx_golden200.npy", idx)
        subprocess.run(["ssh", *SSH, f"mkdir -p {GDIR}"], check=True)
        subprocess.run(["scp", "-q", *OPTS, f"{td}/idx_golden200.npy", f"{HOST}:{GDIR}/"], check=True)
    script = (f"#!/bin/bash -l\nmodule load conda/2025.09; eval \"$(conda shell.bash hook)\"; conda activate {ROOT}/env-fenics2019\n"
              f"cd {ROOT}/host; export OMP_NUM_THREADS=1 MM_ROOT={ROOT} MM_RUN_ID=golden\npids=\"\"\n"
              f"for k in $(seq 0 {W-1}); do DIJITSO_CACHE_DIR={GDIR}/dj$k python mm_batch.py fine test {GDIR}/idx_golden200.npy $k {W} {GDIR} "
              f"> {GDIR}/w$k.log 2>&1 & pids=\"$pids $!\"; done\nrc=0; for p in $pids; do wait $p || rc=$?; done; exit $rc\n")
    r = subprocess.run(["ssh", *SSH, f"cat > {GDIR}/job.sh <<'EOS'\n{script}EOS\nsbatch --parsable -A {ACCT} -p {PART} --job-name=mm-fine-golden "
                        f"--comment=mm:golden -n 1 -c {W} -t 01:00:00 -o {GDIR}/slurm.out {GDIR}/job.sh"], capture_output=True, text=True)
    print(r.stdout, r.stderr)
elif cmd == "fetch":
    out = sys.argv[2]; os.makedirs(out, exist_ok=True)
    for f in (f"{GDIR}/fine_test_w*.npz", f"{GDIR}/idx_golden200.npy", f"{ROOT}/data/X_test_all.npy"):
        subprocess.run(["scp", "-q", *OPTS, f"{HOST}:{f}", out], check=True)
else:
    out, xo, yo, mo = sys.argv[2:6]
    idx = np.load(f"{out}/idx_golden200.npy"); assert (idx == golden_idx()).all()
    got = {}
    for f in glob.glob(f"{out}/fine_test_w*.npz"):
        z = np.load(f)
        for i, e, s in zip(z["idx"], z["energy13"], z["status"]):
            assert str(s) == "ok", (int(i), str(s))
            got[int(i)] = e
    assert set(got) == set(idx.tolist()), "missing solves"
    Xall = np.load(f"{out}/X_test_all.npy")[idx]
    assert (Xall == np.round(Xall)).all() and Xall.min() >= 0 and Xall.max() <= 255
    X = Xall.astype(np.uint8); Y = np.array([got[int(i)][12] for i in idx], dtype=np.float64)
    assert np.isfinite(Y).all() and (Y > 0).all()
    np.save(xo, X); np.save(yo, Y)
    man = {"case": "mechanical-mnist", "generator": "host/gen_golden_testset.py (fine solves through host/mm_batch.py, run id golden)",
           "params": {"split": "MNIST test", "index_rule": "np.random.RandomState(7002).permutation(10000)[100:300]", "fidelity": "fine"},
           "shapes": {"X": list(X.shape), "Y": list(Y.shape)}, "dtype": {"X": "uint8", "Y": "float64"},
           "target": "strain energy at load step 12 (column 12 of the 13-step table, step 0 subtracted), fine model",
           "sha256": {"X_test": sha(X), "Y_test": sha(Y)},
           "sha256_basis": "hashlib.sha256 of np.ascontiguousarray(array).tobytes()"}
    json.dump(man, open(mo, "w"), indent=2)
    print(json.dumps(man["sha256"]), "Y range", Y.min(), Y.max())
