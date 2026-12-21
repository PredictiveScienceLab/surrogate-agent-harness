"""harness/p7_gpu.py: one GPU job at a time per run, and the slot check before a session."""
import pytest

from harness import p7_gpu as G

R = "p7-burgers-full-run-0001"


def q(*rows):
    return "\n".join("|".join(r) for r in rows) + "\n"


def job(i, state, reason="None", run=R, user="your-username", acct="account-c", gres="gres/gpu:1"):
    return (str(i), acct, user, state, reason, gres, f"study:{run}", f"/scratch/x/p7/{run}/j")


ME = "@@me your-username\n"
AG = "account-gpu"


def dec(*rows, run=R):
    jobs, me, _ = G.parse(q(*rows) + ME)
    return G.decide(jobs, run, me)


def test_hold_flag_is_added_once():
    c = {"profiles": {"gautschi-gpu": {"submit_args": ["--comment=study:x"]}, "gautschi-cpu": {"submit_args": []}}}
    G.hold_gpu_submissions(G.hold_gpu_submissions(c))
    assert c["profiles"]["gautschi-gpu"]["submit_args"] == ["--comment=study:x", "--hold"]
    assert c["profiles"]["gautschi-cpu"]["submit_args"] == []
    assert c["profiles"]["gautschi-gpu"]["slurm_defaults"]["account"] == G.GPU_ACCOUNT == "account-c"
    assert "slurm_defaults" not in c["profiles"]["gautschi-cpu"]
    assert all(a in G.SQUEUE and a in G.slot_command("r") for a in G.ACCOUNTS)
    assert list(G.ACCOUNTS) == ["account-c", AG] and "account-cpu" not in G.SQUEUE


def test_release_oldest_only_when_nothing_running_or_in_line():
    held = [job(12, "PENDING", "JobHeldUser"), job(11, "PENDING", "JobHeldUser")]
    assert dec(*held)["release"] == ["11"] and dec(*held)["account"] == "account-c" and not dec(*held)["move"]
    assert dec(*held, job(10, "RUNNING"))["release"] == []
    assert dec(*held, job(10, "PENDING", "AssocGrpGRES"))["release"] == []
    assert dec(*held, job(10, "PENDING", "Dependency"))["release"] == []
    # a job whose dependency can never be met does not block the line; another run's job takes one opening of two
    assert dec(*held, job(10, "PENDING", "DependencyNeverSatisfied"))["release"] == ["11"]
    assert dec(*held, job(9, "RUNNING", run="p7-burgers-bare-run-0001"))["release"] == ["11"]


def test_account_is_chosen_at_release():
    held = job(11, "PENDING", "JobHeldUser")
    other = "p7-ks-bare-run-0001"
    full = [job(1, "RUNNING", run=other), job(2, "RUNNING", run="p7-ks-full-run-0001")]
    # account-f full, the shared account quiet: the job moves there
    d = dec(held, *full)
    assert d["release"] == ["11"] and d["account"] == AG and d["move"]
    # our own job waiting in line on account-f takes the opening (we do not compete with ourselves)
    d = dec(held, full[0], job(2, "PENDING", "Priority", run=other))
    assert d["account"] == AG
    # somebody else running OR waiting on the shared account: defer, the job stays held
    for theirs in (job(5, "RUNNING", user="al", acct=AG, run="x"), job(5, "PENDING", "Priority", user="al", acct=AG, run="x")):
        d = dec(held, *full, theirs)
        assert d["release"] == [] and d["no_opening"]
    # their held jobs do not count; ours on the shared account do
    assert dec(held, *full, job(5, "PENDING", "JobHeldUser", user="al", acct=AG, run="x"))["account"] == AG
    ours = [job(6, "RUNNING", acct=AG, run=other), job(7, "RUNNING", acct=AG, run=other)]
    assert dec(held, *full, *ours)["no_opening"]
    # a job submitted under the shared account goes back to account-f when account-f is open; a 2-GPU job needs 2 openings
    d = dec(job(11, "PENDING", "JobHeldUser", acct=AG))
    assert d["account"] == "account-c" and d["move"]
    assert dec(job(11, "PENDING", "JobHeldUser", gres="gres/gpu:h100:2"), full[0])["account"] == AG


def test_capacity_counts_what_others_leave_us():
    cap = lambda *rows: G.capacity(G.parse(q(*rows) + ME)[0], "your-username")   # noqa: E731
    assert cap() == 4 and cap(job(1, "RUNNING"), job(2, "RUNNING", acct=AG)) == 4       # ours do not reduce it
    assert cap(job(1, "PENDING", "Priority", user="al", acct=AG)) == 2                    # defer: all or nothing
    assert cap(job(1, "RUNNING", user="ib"), job(2, "PENDING", "JobHeldUser", user="al", acct=AG)) == 3


def test_unheld_submissions_are_held_and_two_running_is_a_violation():
    d = dec(job(10, "RUNNING"), job(11, "PENDING", "Priority"))
    assert d["hold"] == ["11"] and not d["violation"]
    d = dec(job(11, "PENDING", "Priority"), job(12, "PENDING", "Resources"))
    assert d["hold"] == ["12"] and d["release"] == []
    assert dec(job(10, "RUNNING"), job(11, "RUNNING", acct=AG))["violation"]


def test_gate_releases_under_the_lock_and_logs_account_and_wait():
    sent, now = [], [100.0]
    state = {"q": q(job(11, "PENDING", "JobHeldUser"), job("12_3", "PENDING", "JobHeldUser"),
                    job(1, "RUNNING", run="a"), job(2, "RUNNING", run="b")) + ME}

    def ssh(cmd):
        sent.append(cmd)
        if cmd.startswith("squeue"):
            return state["q"]
        if cmd.startswith("D="):
            return "@@LOCKED\n" + state["q"]
        return ""
    g = G.Gate(R, ssh, slot_dir="/s", clock=lambda: now[0])
    g.step()
    assert sent[-1] == f"scontrol update JobId=11 Account={AG} && scontrol release 11; rmdir /s/.lock"
    assert g.report["released"] == ["11"] and g.report["jobs"]["11"]["account"] == AG
    state["q"] = q(job(11, "RUNNING", acct=AG)) + ME
    now[0] = 145.0
    g.step()
    assert g.report["jobs"]["11"]["wait_s"] == 45.0

    # lock taken by another session: nothing released this poll; the opening gone under the lock: only unlock
    busy = G.Gate(R, lambda c: "@@BUSY\n" if c.startswith("D=") else q(job(11, "PENDING", "JobHeldUser")) + ME)
    busy.step()
    assert busy.report["released"] == [] and busy.report["lock_busy"] == 1 and busy.report["errors"] == 0
    sent.clear()
    gone = q(job(11, "PENDING", "JobHeldUser"), job(1, "RUNNING", run="a"), job(2, "RUNNING", run="b"),
             job(3, "RUNNING", run="c", acct=AG), job(4, "RUNNING", run="d", acct=AG)) + ME
    G.Gate(R, lambda c: sent.append(c) or ("@@LOCKED\n" + gone if c.startswith("D=")
                                          else q(job(11, "PENDING", "JobHeldUser")) + ME), slot_dir="/s").step()
    assert sent[-1] == "rmdir /s/.lock"

    def broken(cmd):
        raise RuntimeError("no route")
    b = G.Gate(R, broken)
    b.step()
    assert b.report["errors"] == 1 and "no route" in b.report["last_error"]


NODES = ("@@nodes\ng001 mix gpu:h100:8(S:0-1) gpu:h100:7(IDX:0-6)\ng002 alloc gpu:h100:8 gpu:h100:8(IDX:0-7)\n"
         "g003 drain gpu:h100:8 gpu:h100:0(IDX:N/A)\n")


def snap(slots=0, first=True, rows=(), nodes=NODES):
    return (f"banner\n@@LOCKED\n@@mine /s/5-{R}.wait\n@@first /s/{'5-' + R if first else '4-other'}.wait\n"
            f"@@slots {slots}\n" + q(*rows) + ME + nodes)


def waiter_case(case, answers, **kw):
    sent, naps = [], []

    def ssh(cmd):
        sent.append(cmd)
        return answers.pop(0) if cmd.startswith("D=") else ""
    r = G.wait_for_slot(case, R, ssh, slot_dir="/s", sleep=naps.append, log=lambda m: None, **kw)
    return r, sent, naps


def waiter(answers, **kw):
    return waiter_case("kuramoto-sivashinsky", answers, **kw)


def test_slot_is_taken_when_free_and_every_case_waits():
    r, sent, naps = waiter([snap(rows=[job(1, "RUNNING", user="ib")])])
    assert r["needed"] and r["others_at_start"] == 1 and r["sessions_at_start"] == 0 and r["polls"] == 1
    assert r["capacity_at_start"] == 3 and r["pool_free_at_start"] == 1 and naps == []
    assert sent[1] == f"touch /s/{R}.slot; rm -f /s/*-{R}.wait; rmdir /s/.lock"
    for cheap in ("concrete", "autoinjector"):          # the tabular cases take a slot too
        r2, sent2, _ = waiter_case(cheap, [snap()])
        assert r2["needed"] and sent2[-1].startswith("touch ")
    assert not G.NO_SLOT
    assert G.release_slot(R, sent.append) is None and f"/{R}.slot " in sent[-1] and sent[-1].startswith("rm -f ")


def test_slot_waits_for_capacity_for_its_turn_and_for_a_free_gpu():
    theirs = [job(1, "PENDING", "Priority", user="al", acct=AG)]             # shared account busy: capacity 2
    full_pool = "@@nodes\ng002 alloc gpu:h100:8 gpu:h100:8(IDX:0-7)\ng003 drain gpu:h100:8 gpu:h100:0(IDX:N/A)\n"
    r, sent, naps = waiter(["@@BUSY\n", snap(slots=2, rows=theirs), snap(slots=1, first=False), snap(nodes=full_pool),
                            snap(slots=3)])
    assert naps == [3.0, 60.0, 60.0, 60.0] and r["polls"] == 5 and r["sessions_at_start"] == 3
    assert sent.count("rmdir /s/.lock") == 3 and sent[-1].startswith("touch ")     # every refusal frees the lock


def test_gate_keeps_its_slot_alive():
    sent = []
    G.Gate(R, lambda c: sent.append(c) or "", slot="/s/x.slot").step()
    assert sent[0].startswith("touch /s/x.slot; squeue")


def test_slot_refuses_to_start_blind():
    def broken(cmd):
        raise RuntimeError("no route")
    with pytest.raises(RuntimeError, match="refusing to start"):
        G.wait_for_slot("kuramoto-sivashinsky", R, broken, max_errors=2, sleep=lambda s: None, log=lambda m: None)
    with pytest.raises(RuntimeError, match="refusing to start"):
        G.wait_for_slot("kuramoto-sivashinsky", R, lambda c: "@@LOCKED\ngarbage\n", max_errors=2, sleep=lambda s: None,
                        log=lambda m: None)


def test_gate_thread_starts_and_stops_cleanly():
    """Runs the real thread: a shadowed Thread attribute broke join() on Python 3.12 only."""
    g = G.Gate(R, lambda c: "", interval=0.01)
    g.start()
    rep = g.stop()
    assert not g.is_alive() and "stop_error" not in rep and rep["errors"] == 0
    assert not hasattr(__import__("threading").Thread, "_halt")
    assert "stop_error" not in G.Gate(R, lambda c: "").stop()          # never started


def test_gate_records_polls_with_more_sessions_than_gpus():
    """Another user starts on the deferring account after we were admitted: recorded, nothing else changes."""
    now, state = [10.0], {"others": []}

    def ssh(cmd):
        assert 'echo @@slots $(find /s -name "*.slot"' in cmd
        return q(job(1, "RUNNING"), job(2, "RUNNING", run="b"), job(3, "RUNNING", run="c", acct=AG),
                 *state["others"]) + ME + "@@slots 3\n"
    g = G.Gate(R, ssh, slot_dir="/s", clock=lambda: now[0])
    g.step()
    assert g.report["short"] == {"polls": 0, "first": None, "last": None, "capacity_min": 4, "capacity_first": 4,
                                 "sessions_max": 3}
    state["others"] = [job(9, "PENDING", "Priority", run="k", user="other", acct=AG)]
    for t in (25.0, 40.0):
        now[0] = t
        g.step()
    assert g.report["short"] == {"polls": 2, "first": 25.0, "last": 40.0, "capacity_min": 2, "capacity_first": 4,
                                 "sessions_max": 3}
    # an answer without the slot count (old remote, error) records nothing
    blind = G.Gate(R, lambda c: q(job(1, "RUNNING")) + ME)
    blind.step()
    assert blind.report["short"]["capacity_first"] is None and blind.report["errors"] == 0
