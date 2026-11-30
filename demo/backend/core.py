"""IceFrog demo backend logic (Group 5). No web framework in here: main.py exposes it with FastAPI.

* Telemetry: a background thread samples the real hardware 4 times a second
    GPU   via NVIDIA NVML (nvidia-ml-py): power, utilisation, temperature, clocks, memory, fan
    CPU / RAM / battery via psutil
  and integrates GPU power into energy, for the whole session and for each run.
* collect_data(): reads every result you produced (results/*.csv, simulator-artifact/*/summary.json)
* start_run(): starts one real run at a time and keeps its output for the frontend
    profile  train.py --profile                        (paper Fig. 5 on our GPU)
    tuner    train.py --mode tuner/vanilla --epochs N  (live layer tuner)
    pair     two train.py --bench jobs on one GPU      (Novelty 2 measurement)
    fit      fit_slowdown.py                           (retrain the slowdown predictor)
    sim      the authors' simulator.py on one workload (IceFrog / baselines, EcoFrog, Novelty 2)

Set ICEFROG_FAKE_TELEMETRY=1 only to try the interface on a machine without an NVIDIA GPU:
the values are then synthetic and the interface labels them DEMO DATA.
"""
import csv
import glob
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time

BACKEND = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("ICEFROG_ROOT") or os.path.dirname(os.path.dirname(BACKEND))   # the icefrog folder
RESULTS = os.path.join(ROOT, "results")
SIM = os.path.join(ROOT, "simulator-artifact")
PY = sys.executable
FAKE = os.environ.get("ICEFROG_FAKE_TELEMETRY") == "1"


# ================================================================ telemetry
class Telemetry:
    HZ = 4
    KEEP = 4 * 180          # 3 minutes of history

    def __init__(self):
        self.lock = threading.Lock()
        self.samples = []
        self.seq = 0
        self.energy_j = 0.0
        self.static = {"source": "none", "gpu_name": None, "power_limit_w": None, "mem_total_gb": None,
                       "driver": None, "clock_max_mhz": None, "error": None}
        self.nv = self.h = self.ps = None
        if not FAKE:
            try:
                import pynvml
                pynvml.nvmlInit()
                self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
                name = pynvml.nvmlDeviceGetName(self.h)
                self.static.update(source="nvml", gpu_name=name.decode() if isinstance(name, bytes) else name,
                                   mem_total_gb=pynvml.nvmlDeviceGetMemoryInfo(self.h).total / 2**30)
                drv = pynvml.nvmlSystemGetDriverVersion()
                self.static["driver"] = drv.decode() if isinstance(drv, bytes) else drv
                self.static["power_limit_w"] = self._try(lambda: pynvml.nvmlDeviceGetEnforcedPowerLimit(self.h) / 1000)
                self.static["clock_max_mhz"] = self._try(lambda: pynvml.nvmlDeviceGetMaxClockInfo(self.h, pynvml.NVML_CLOCK_SM))
            except Exception as e:
                self.static["error"] = f"NVIDIA GPU not readable: {e}"
        else:
            self.static.update(source="demo", gpu_name="DEMO DATA (no GPU read)", power_limit_w=None,
                               mem_total_gb=6.0, driver="-", clock_max_mhz=3105)
        try:
            import psutil
            self.ps = psutil
            psutil.cpu_percent(None)
        except Exception:
            self.ps = None
        threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def _try(fn):
        try:
            return fn()
        except Exception:
            return None

    def _gpu(self):
        nv, h = self.nv, self.h
        if self.static["source"] == "demo":
            busy = 0.0 if RUN["done"] else 1.0
            t = time.time()
            util = busy * (96 + 3 * math.sin(t)) + (1 - busy) * random.uniform(0, 4)
            return {"power_w": 13.6 + util / 100 * (58 + 6 * math.sin(t / 7)), "util": util, "mem_util": util * 0.4,
                    "temp_c": 45 + util * 0.27, "sm_mhz": 300 + util / 100 * 2430, "mem_used_gb": 0.6 + busy * 1.1,
                    "fan": None, "pstate": 0 if busy else 8}
        if nv is None:
            return {}
        util = self._try(lambda: nv.nvmlDeviceGetUtilizationRates(h))
        mem = self._try(lambda: nv.nvmlDeviceGetMemoryInfo(h))
        return {
            "power_w": self._try(lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000),
            "util": util.gpu if util else None,
            "mem_util": util.memory if util else None,
            "temp_c": self._try(lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
            "sm_mhz": self._try(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
            "mem_used_gb": mem.used / 2**30 if mem else None,
            "fan": self._try(lambda: nv.nvmlDeviceGetFanSpeed(h)),
            "pstate": self._try(lambda: nv.nvmlDeviceGetPerformanceState(h)),
        }

    def _host(self):
        ps = self.ps
        if ps is None:
            return {}
        out = {"cpu": self._try(lambda: ps.cpu_percent(None))}
        vm = self._try(ps.virtual_memory)
        if vm:
            out.update(ram_used_gb=vm.used / 2**30, ram_total_gb=vm.total / 2**30)
        b = self._try(ps.sensors_battery)
        if b is None and self.static["source"] == "demo":
            out.update(battery=81.0, plugged=True, battery_min=None)
        if b:
            out.update(battery=b.percent, plugged=b.power_plugged,
                       battery_min=None if b.secsleft in (ps.POWER_TIME_UNLIMITED, ps.POWER_TIME_UNKNOWN) else b.secsleft / 60)
        return out

    def _loop(self):
        dt = 1 / self.HZ
        while True:
            t0 = time.time()
            s = {"t": t0, **self._gpu(), **self._host()}
            with LOCK:
                s["run_id"] = RUN["id"] if not RUN["done"] else None
                s["run_kind"] = RUN["kind"] if not RUN["done"] else None
            p = s.get("power_w")
            with self.lock:
                if p is not None:
                    self.energy_j += p * dt
                    if s["run_id"] is not None:
                        RUN["energy_j"] += p * dt
                        RUN["peak_w"] = max(RUN["peak_w"], p)
                        RUN["power_sum"] += p
                        RUN["power_n"] += 1
                    if s.get("temp_c") is not None and s["run_id"] is not None:
                        RUN["peak_temp"] = max(RUN["peak_temp"], s["temp_c"])
                s["energy_j"] = self.energy_j
                s["run_energy_j"] = RUN["energy_j"]
                self.seq += 1
                s["seq"] = self.seq
                self.samples.append(s)
                if len(self.samples) > self.KEEP:
                    del self.samples[: len(self.samples) - self.KEEP]
            time.sleep(max(0.0, dt - (time.time() - t0)))

    def since(self, seq):
        with self.lock:
            new = [s for s in self.samples if s["seq"] > seq] if seq else list(self.samples)
            return {"static": self.static, "samples": new, "seq": self.seq}


# ================================================================ reading results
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
        "energy_per_workload": e,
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
    data["run_log"] = list(RUN_LOG)
    return data


# ================================================================ live runs
LOCK = threading.Lock()
RUN = {"id": 0, "kind": None, "lines": [], "base": 0, "done": True, "rc": None, "procs": [],
       "started": 0.0, "ended": 0.0, "result": None, "params": {},
       "energy_j": 0.0, "peak_w": 0.0, "peak_temp": 0.0, "power_sum": 0.0, "power_n": 0}
RUN_LOG = []          # finished runs with their measured energy (this session)
MAX_LINES = 20000
JOB_MODELS = {"resnet18", "mobilenet_v2"}


def _reader(proc, prefix):
    for line in iter(proc.stdout.readline, ""):
        line = line.rstrip()
        if not line or line.startswith("Namespace(") or line.startswith("{'"):   # simulator noise
            continue
        with LOCK:
            RUN["lines"].append(prefix + line)
            if len(RUN["lines"]) > MAX_LINES:
                cut = len(RUN["lines"]) - MAX_LINES
                del RUN["lines"][:cut]
                RUN["base"] += cut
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
            RUN["ended"] = time.time()
            dur = RUN["ended"] - RUN["started"]
            RUN_LOG.append({"id": run_id, "kind": RUN["kind"], "params": RUN["params"], "rc": RUN["rc"],
                            "started": RUN["started"], "seconds": dur, "energy_j": RUN["energy_j"],
                            "avg_w": RUN["power_sum"] / RUN["power_n"] if RUN["power_n"] else None,
                            "peak_w": RUN["peak_w"] or None, "peak_temp": RUN["peak_temp"] or None,
                            "result": result})
            del RUN_LOG[:-50]


def _spawn(cmd, cwd):
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    return subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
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


def _live_workload(load):
    """The live view runs one workload (workload-1), so its per-step job list is one coherent cluster."""
    src = os.path.join(SIM, f"workloads-{load}", "workload-1.csv")
    if not os.path.isfile(src):
        raise RuntimeError(f"{src} not found")
    dst_dir = os.path.join(SIM, "live_workloads", load)
    os.makedirs(dst_dir, exist_ok=True)
    shutil.copyfile(src, os.path.join(dst_dir, "workload-1.csv"))
    return f"live_workloads/{load}/"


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
    cmd = [PY, "-u", "simulator.py", f"--policy={policy}", f"--workload={_live_workload(load)}",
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
    after = None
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
    elif kind == "solo":
        jobs = [(_bench_cmd(p.get("a", {}), 10, 15), ROOT, "[A] ")]
    elif kind == "fit":
        jobs = [([PY, "-u", "fit_slowdown.py"], ROOT, "")]
    elif kind == "sim":
        cmd, out = _sim_cmd(p)
        jobs = [(cmd, SIM, "")]
        folder = os.path.join(SIM, out)
        after = lambda: {"folder": out, "summary": sim_summary(folder)}
    else:
        raise ValueError("unknown run kind")

    with LOCK:
        RUN.update(id=RUN["id"] + 1, kind=kind, lines=[], base=0, done=False, rc=None, result=None,
                   started=time.time(), ended=0.0, params=p, procs=[],
                   energy_j=0.0, peak_w=0.0, peak_temp=0.0, power_sum=0.0, power_n=0)
        RUN["lines"].append("$ python " + " ".join(jobs[0][0][1:]))
        for cmd, cwd, prefix in jobs:
            proc = _spawn(cmd, cwd)
            RUN["procs"].append(proc)
            threading.Thread(target=_reader, args=(proc, prefix), daemon=True).start()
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
        base, n = RUN["base"], RUN["base"] + len(RUN["lines"])
        lines = RUN["lines"][max(0, since - base):] if since <= n else []
        return {"id": RUN["id"], "kind": RUN["kind"], "done": RUN["done"], "rc": RUN["rc"], "n": n,
                "lines": lines[:3000], "next": max(since, base) + min(len(lines), 3000) if lines else n,
                "result": RUN["result"], "energy_j": RUN["energy_j"],
                "elapsed": ((RUN["ended"] if RUN["done"] else time.time()) - RUN["started"]) if RUN["started"] else 0}


TELEMETRY = Telemetry()
