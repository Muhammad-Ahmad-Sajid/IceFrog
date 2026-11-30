"""IceFrog demo backend logic (Group 5). No web framework in here: main.py exposes it with FastAPI.

* collect_data(): reads every result you produced
    results/*.csv                      training runs, GPU profile, gradient variance, sharing pairs
    simulator-artifact/*/summary.json  cluster simulator runs (IceFrog, baselines, Novelty 1 and 2)
* start_run(): starts one real run at a time and keeps its output for the frontend
    profile  train.py --profile                       (paper Fig. 5 on our GPU, about 2 minutes)
    tuner    train.py --mode tuner/vanilla --epochs N (live layer tuner)
    pair     two train.py --bench jobs on one GPU     (Novelty 2 measurement, about 1 minute)
    sim      the authors' simulator.py                (IceFrog / Lucid / Optimus / Pollux, EcoFrog, Novelty 2)
"""
import csv
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time

BACKEND = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("ICEFROG_ROOT") or os.path.dirname(os.path.dirname(BACKEND))   # the icefrog folder
RESULTS = os.path.join(ROOT, "results")
SIM = os.path.join(ROOT, "simulator-artifact")
PY = sys.executable


# ---------------------------------------------------------------- reading results
def read_csv(path):
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def sim_summary(folder):
    try:
        with open(os.path.join(folder, "summary.json"), encoding="utf-8") as f:
            s = json.load(f)
    except Exception:
        return None
    e = s.get("energy_kwh") or {}
    return {
        "mean_h": s.get("mean", 0) / 3600,
        "per_workload_h": {k: v / 3600 for k, v in (s.get("avgs") or {}).items()},
        "energy_kwh": (sum(e.values()) / len(e)) if e else None,
    }


def collect_data():
    data = {"root": ROOT, "has_results": os.path.isdir(RESULTS), "has_sim": os.path.isdir(SIM)}

    runs = {}
    for p in sorted(glob.glob(os.path.join(RESULTS, "*.csv"))):
        name = os.path.splitext(os.path.basename(p))[0]
        if name == "test" or any(k in name for k in ("unitvar", "profile", "pairs", "slowdown")):
            continue
        rows = read_csv(p)
        if rows and "test_acc" in rows[0]:
            runs[name] = rows
    data["runs"] = runs

    data["profiles"] = {os.path.splitext(os.path.basename(p))[0]: read_csv(p)
                        for p in sorted(glob.glob(os.path.join(RESULTS, "profile_*.csv")))}
    data["unitvar"] = {os.path.basename(p)[:-len("_unitvar.csv")]: read_csv(p)
                       for p in sorted(glob.glob(os.path.join(RESULTS, "*_unitvar.csv")))}
    data["pairs"] = read_csv(os.path.join(RESULTS, "pairs2.csv"))
    data["slowdown_eval"] = read_csv(os.path.join(RESULTS, "slowdown_eval.csv"))

    sims, jobs = {}, {}
    if os.path.isdir(SIM):
        folders = sorted(glob.glob(os.path.join(SIM, "*"))) + sorted(glob.glob(os.path.join(SIM, "live_runs", "*")))
        for d in folders:
            if os.path.isdir(d):
                s = sim_summary(d)
                if s:
                    sims[os.path.relpath(d, SIM).replace("\\", "/")] = s
        for load in ("1.0", "2.0", "3.0", "4.0"):
            files = glob.glob(os.path.join(SIM, f"workloads-{load}", "*.csv"))
            if files:
                jobs[load] = max(len(read_csv(f)) for f in files)
    data["sims"] = sims
    data["workload_jobs"] = jobs
    return data


# ---------------------------------------------------------------- live runs
LOCK = threading.Lock()
RUN = {"id": 0, "kind": None, "lines": [], "done": True, "rc": None, "procs": [],
       "started": 0.0, "result": None, "params": {}}
# The simulator prints a lot; keep only the progress lines.
KEEP_SIM = re.compile(r"SIMULATOR TIME|Completed jobs|Average JCT|Error|Traceback|Exception|Assertion")
JOB_MODELS = {"resnet18", "mobilenet_v2"}


def _reader(proc, prefix, keep):
    for line in iter(proc.stdout.readline, ""):
        line = line.rstrip()
        if not line or (keep and not keep.search(line)):
            continue
        with LOCK:
            RUN["lines"].append(prefix + line)
            if len(RUN["lines"]) > 5000:
                del RUN["lines"][:1000]
    proc.stdout.close()


def _watch(run_id, after):
    rcs = [p.wait() for p in RUN["procs"]]
    result = None
    if after:
        try:
            result = after()
        except Exception as e:      # report, do not crash the server
            result = {"error": str(e)}
    with LOCK:
        if RUN["id"] == run_id:
            RUN["rc"] = max(rcs) if rcs else 0
            RUN["result"] = result
            RUN["done"] = True


def _spawn(cmd, cwd):
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    return subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            bufsize=1, encoding="utf-8", errors="replace", creationflags=flags)


def _num(v, lo, hi, cast=float):
    v = cast(v)
    if not lo <= v <= hi:
        raise ValueError(f"value {v} is outside {lo}..{hi}")
    return v


def _bench_cmd(job, warmup, seconds):
    model, batch, frozen = job.get("model"), int(job.get("batch", 0)), int(job.get("frozen", -1))
    if model not in JOB_MODELS or batch not in (32, 64, 128, 256) or not 0 <= frozen <= 18:
        raise ValueError("unknown job configuration")
    return [PY, "-u", "train.py", "--bench", "--model", model, "--batch", str(batch),
            "--freeze", str(frozen), "--warmup", str(warmup), "--seconds", str(seconds)]


def _sim_cmd(p):
    if not os.path.isdir(SIM):
        raise RuntimeError("simulator-artifact folder not found in the icefrog folder")
    policy = p.get("policy", "simple_icefrog")
    load = str(p.get("load", "1.0"))
    if load not in ("1.0", "2.0", "3.0", "4.0"):
        raise ValueError("load must be 1.0, 2.0, 3.0 or 4.0")
    lam = _num(p.get("lambda_e", 0), 0, 10)
    truth, belief = p.get("truth", "authors"), p.get("belief", "const")
    name = f"{policy}_{load}x_l{lam:g}_{truth}_{belief}_{int(time.time())}"
    out = f"live_runs/{name}"
    os.makedirs(os.path.join(SIM, out), exist_ok=True)
    cmd = [PY, "-u", "simulator.py", f"--policy={policy}", f"--workload=workloads-{load}/",
           "--yaml=config/macro/fairness-1.yaml", f"--output={out}", "--min-nodes=12", "--num-gpus=4"]
    if policy == "simple_icefrog":
        cmd += ["--batch_fixed=True", "--GPUSharing=True", "--interval=300"]
        if lam > 0:
            cmd += [f"--lambda_e={lam:g}"]
        if truth == "measured":
            cmd += ["--truth=measured", "--fix_partner=True"]
            if belief == "learned":
                cmd += ["--belief=learned"]
    elif policy == "lucid":
        cmd += ["--GPUSharing=True", "--interval=30"]
    elif policy in ("optimus", "simple_pollux"):
        cmd += ["--freeze=None", "--GPUSharing=False", "--interval=120"]
    else:
        raise ValueError("unknown policy")
    return cmd, out


def start_run(kind, p):
    p = p or {}
    with LOCK:
        if not RUN["done"]:
            raise RuntimeError("Another run is still going. Stop it first.")
    after, keep = None, None
    if kind == "profile":
        jobs = [([PY, "-u", "train.py", "--profile"], ROOT, "")]
    elif kind == "tuner":
        mode = p.get("mode", "tuner")
        if mode not in ("tuner", "vanilla"):
            raise ValueError("mode must be tuner or vanilla")
        ep = _num(p.get("epochs", 8), 2, 40, int)
        fa = _num(p.get("freeze_after", 4), 0, 40)
        jobs = [([PY, "-u", "train.py", "--mode", mode, "--epochs", str(ep), "--freeze-after", f"{fa:g}",
                  "--out", f"results/live_{mode}.csv"], ROOT, "")]
    elif kind == "pair":
        jobs = [(_bench_cmd(p.get("a", {}), 25, 25), ROOT, "[A] "), (_bench_cmd(p.get("b", {}), 25, 25), ROOT, "[B] ")]
    elif kind == "sim":
        cmd, out = _sim_cmd(p)
        jobs = [(cmd, SIM, "")]
        keep = KEEP_SIM
        folder = os.path.join(SIM, out)
        after = lambda: {"folder": out, "summary": sim_summary(folder)}
    else:
        raise ValueError("unknown run kind")

    with LOCK:
        RUN.update(id=RUN["id"] + 1, kind=kind, lines=[], done=False, rc=None, result=None,
                   started=time.time(), params=p, procs=[])
        shown = ["python"] + jobs[0][0][1:]
        RUN["lines"].append("$ " + " ".join(shown))
        for cmd, cwd, prefix in jobs:
            proc = _spawn(cmd, cwd)
            RUN["procs"].append(proc)
            threading.Thread(target=_reader, args=(proc, prefix, keep), daemon=True).start()
        run_id = RUN["id"]
    threading.Thread(target=_watch, args=(run_id, after), daemon=True).start()
    return run_id


def stop_run():
    with LOCK:
        procs = list(RUN["procs"])
    for proc in procs:
        try:
            if os.name == "nt":   # also stops the simulator's worker processes
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            else:
                proc.terminate()
        except Exception:
            pass


def status(since=0):
    with LOCK:
        n = len(RUN["lines"])
        lines = RUN["lines"][since:] if since <= n else RUN["lines"][-200:]
        return {"id": RUN["id"], "kind": RUN["kind"], "done": RUN["done"], "rc": RUN["rc"], "n": n,
                "lines": lines, "result": RUN["result"],
                "elapsed": (time.time() - RUN["started"]) if RUN["started"] else 0}
