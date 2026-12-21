"""METERED worker: solve a list of bitmaps in ONE process (form compiled once). The only sanctioned solver entry point.
usage: mm_batch.py <fidelity> <split train|test> <idx.npy> <worker k> <nworkers> <outdir>
env:   MM_ROOT     cluster scratch root (default: the pilot root)
       MM_RUN_ID   run id the solves are charged to (required; [A-Za-z0-9_-], <= 64 chars)
Before any solve this worker records ALL of its bitmaps in $MM_ROOT/ledgers/<run_id>/<fidelity>.jsonl (host/mm_meter.py) and
exits 3 with 'MM_CAP_EXCEEDED' if that would exceed the per-run fine cap. Coarse solves are logged, uncapped.
Saves <outdir>/<fid>_<split>_w<k>.npz with idx, energy13, disp, seconds, status, t_setup, t_first."""
import sys, time, os, json, hashlib
import numpy as np
import mm_meter

DEFAULT_ROOT = "/scratch/gautschi/your-username/surrogate-skill-p7/mechanical-mnist"


def main():
    t_imp = time.time()
    fid, split, idxfile, k, nw, outdir = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    R = os.environ.get("MM_ROOT", DEFAULT_ROOT)
    run_id = os.environ.get("MM_RUN_ID", "")
    if fid not in ("fine", "coarse") or split not in ("train", "test"):
        print("MM_USAGE: bad fidelity/split", file=sys.stderr); return 2
    if not mm_meter.valid_run_id(run_id):
        print("MM_BAD_RUN_ID: set MM_RUN_ID to [A-Za-z0-9_-]{1,64}, got %r" % run_id, file=sys.stderr); return 2
    idx_all = np.load(idxfile)
    mine = idx_all[k::nw]
    X = np.load("%s/data/X_%s_all.npy" % (R, split), mmap_mode="r")
    if len(mine) and (mine.min() < 0 or mine.max() >= len(X)):
        print("MM_BAD_INDEX: out of range 0..%d" % (len(X) - 1), file=sys.stderr); return 2
    now = time.time()
    recs = [dict(t=now, job=os.environ.get("SLURM_JOB_ID", ""), run=run_id, fidelity=fid, split=split, worker=k,
                 idx=int(i), sha256=hashlib.sha256(np.ascontiguousarray(X[i]).tobytes()).hexdigest()[:16]) for i in mine]
    try:
        n = mm_meter.reserve(R, run_id, fid, recs, mm_meter.cap_for(run_id, fid))
    except mm_meter.CapExceeded as e:
        print(str(e), file=sys.stderr); return 3
    print("MM_LEDGER ok: run %s %s records now %d" % (run_id, fid, n), flush=True)
    from mm_solver import Solver        # FEniCS import only after the ledger accepted the request
    t0 = time.time(); s = Solver(fid); t_setup = time.time() - t0
    E, D, T, S = [], [], [], []
    for i in mine:
        r = s.solve(np.asarray(X[i]))
        E.append(r["energy13"]); D.append(r["disp"] if r["disp"] is not None else np.full((28, 28, 2), np.nan))
        T.append(r["seconds"]); S.append(r["status"])
        print(json.dumps(dict(fid=fid, split=split, idx=int(i), sec=round(r["seconds"], 3), status=r["status"], e12=float(r["energy13"][12]))), flush=True)
    os.makedirs(outdir, exist_ok=True)
    np.savez("%s/%s_%s_w%d.npz" % (outdir, fid, split, k), idx=mine, energy13=np.array(E), disp=np.array(D), seconds=np.array(T),
             status=np.array(S), t_setup=t_setup, t_import=t0 - t_imp, n_straddle=s.n_straddle, ncell=s.ncell)
    return 0


if __name__ == "__main__":
    sys.exit(main())
