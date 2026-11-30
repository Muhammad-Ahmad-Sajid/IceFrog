import argparse, csv, math, os, threading, time
import torch, torch.nn as nn, torch.nn.functional as F, torchvision

# ---------------- model and data ----------------
def build_model(name="resnet18"):
    if name == "mobilenet_v2":
        m = torchvision.models.mobilenet_v2(num_classes=10)
        m.features[0][0].stride = (1, 1)                  # CIFAR: keep 32x32 at the start
        return m, list(m.features) + [m.classifier]       # 20 freezable units
    m = torchvision.models.resnet18(num_classes=10)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    units = ([nn.ModuleList([m.conv1, m.bn1])] + list(m.layer1) + list(m.layer2)
             + list(m.layer3) + list(m.layer4) + [m.fc])   # 10 freezable units
    return m, units

def set_frozen(units, l):
    for i, u in enumerate(units):
        on = i >= l
        for p in u.parameters():
            p.requires_grad_(on)
        u.train(on)

def load_cifar(dev):
    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616], device=dev).view(1, 3, 1, 1)
    def get(train):
        ds = torchvision.datasets.CIFAR10("data", train=train, download=True)
        x = torch.tensor(ds.data).permute(0, 3, 1, 2).float().div(255).to(dev)
        y = torch.tensor(ds.targets, device=dev)
        return ((x - mean) / std).half(), y
    return get(True), get(False)

def augment(x):
    B, dev = x.size(0), x.device
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (B, 1, 1), device=dev)
    j = torch.randint(0, 9, (B, 1, 1), device=dev)
    ar = torch.arange(32, device=dev)
    rows = (i + ar.view(1, 32, 1)).expand(B, 32, 32)
    cols = (j + ar.view(1, 1, 32)).expand(B, 32, 32)
    b = torch.arange(B, device=dev).view(B, 1, 1)
    x = x.permute(0, 2, 3, 1)[b, rows, cols].permute(0, 3, 1, 2)
    flip = torch.rand(B, device=dev) < 0.5
    return torch.where(flip.view(B, 1, 1, 1), x.flip(3), x).contiguous()

@torch.no_grad()
def evaluate(model, x, y):
    model.eval(); correct = 0
    for i in range(0, len(x), 1000):
        with torch.autocast("cuda", dtype=torch.float16):
            correct += (model(x[i:i + 1000].float()).argmax(1) == y[i:i + 1000]).sum().item()
    return correct / len(x)

# ---------------- power ----------------
class PowerMeter:
    """Samples GPU power and utilisation 10x per second in the background.
    read() returns (average watts, joules, average utilisation %) since the previous read()."""
    def __init__(self):
        import pynvml
        pynvml.nvmlInit(); self.nv = pynvml; self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.w, self.u, self.t = [], [], time.perf_counter()
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()
    def _loop(self):
        while True:
            w = self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000
            u = self.nv.nvmlDeviceGetUtilizationRates(self.h).gpu
            with self.lock:
                self.w.append(w); self.u.append(u)
            time.sleep(0.1)
    def read(self):
        now = time.perf_counter()
        with self.lock:
            w, u, self.w, self.u = self.w, self.u, [], []
        dt, self.t = now - self.t, now
        avg = sum(w) / len(w) if w else 0.0
        return avg, avg * dt, (sum(u) / len(u) if u else 0.0)

# ---------------- training steps ----------------
def train_step(model, opt, scaler, x, y):
    with torch.autocast("cuda", dtype=torch.float16):
        loss = F.cross_entropy(model(x), y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt); scaler.update()

def stats_step(model, units, opt, scaler, x, y):
    """A normal step done as two half-batches, to measure each trainable unit's gradient variance."""
    h = x.size(0) // 2
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        loss = F.cross_entropy(model(x[:h]), y[:h])
    scaler.scale(loss).backward()
    g1 = {p: p.grad.detach().clone() for p in model.parameters() if p.grad is not None}
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        loss = F.cross_entropy(model(x[h:]), y[h:])
    scaler.scale(loss).backward()
    s2 = scaler.get_scale() ** 2
    var, sqr = [], []
    for u in units:
        d = m = None
        for p in u.parameters():
            if p.grad is None or p not in g1:
                continue
            a, b = g1[p].float(), p.grad.float()
            dd, mm = ((a - b) ** 2).sum(), ((a + b) ** 2).sum() / 4
            d = dd if d is None else d + dd
            m = mm if m is None else m + mm
            p.grad.add_(g1[p]).mul_(0.5)
        var.append(None if d is None else (d / 4 / s2).item())
        sqr.append(None if m is None else (m / s2).item())
    scaler.step(opt); scaler.update()
    if any(v is not None and not math.isfinite(v) for v in var):
        return None, None
    return var, sqr

def psi(var, l, form="paper"):
    """Frozen penalty. 'paper' = Eq. 3; 'code' = the formula in the authors' simulator (goodput.py)."""
    if l == 0 or any(v is None for v in var):
        return 1.0
    F_, A_ = sum(var[:l]), sum(var[l:])
    return A_ / (F_ + A_) if form == "paper" else max(0.0, 1 - F_ / A_)

# ---------------- measurement modes ----------------
def profile(model, units, opt, scaler, a, dev):
    """Step time, power, utilisation and memory at every freezing level (paper Fig. 5)."""
    x = torch.randn(4096, 3, 32, 32, device=dev); y = torch.randint(0, 10, (4096,), device=dev)
    pm = PowerMeter(); gpu_mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    rows = []
    for l in range(int(0.9 * len(units)) + 1):
        model.train(); set_frozen(units, l); torch.cuda.reset_peak_memory_stats()
        for _ in range(10):
            idx = torch.randint(0, 4096, (a.batch,), device=dev); train_step(model, opt, scaler, x[idx], y[idx])
        torch.cuda.synchronize(); pm.read(); t0 = time.perf_counter()
        for _ in range(40):
            idx = torch.randint(0, 4096, (a.batch,), device=dev); train_step(model, opt, scaler, x[idx], y[idx])
        torch.cuda.synchronize(); st = (time.perf_counter() - t0) / 40; W, _, U = pm.read()
        r = dict(model=a.model, batch=a.batch, units_total=len(units), frozen_units=l,
                 step_time=round(st, 5), throughput=round(a.batch / st, 1), watts=round(W, 1), util=round(U, 1),
                 mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 3), gpu_mem_gb=round(gpu_mem, 2))
        rows.append(r)
        print(f"frozen {l}/{len(units)}  step {st*1000:6.1f} ms  {r['throughput']:7.0f} img/s"
              f"  {W:5.1f} W  util {U:4.0f}%  mem {r['mem_gb']:.2f} GB")
    out = f"results/profile_{a.model}_b{a.batch}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("saved", out)

def bench(model, units, opt, scaler, a, dev):
    """Train one fixed configuration for a fixed time and report speed, power and memory.
    Used by pair.py, alone and with a second job on the same GPU. start/end are wall-clock
    times of the measuring window, so pair.py can check that two jobs really overlapped."""
    x = torch.randn(4096, 3, 32, 32, device=dev); y = torch.randint(0, 10, (4096,), device=dev)
    model.train(); set_frozen(units, a.freeze)
    pm = PowerMeter(); torch.cuda.reset_peak_memory_stats()
    t_end = time.perf_counter() + a.warmup
    while time.perf_counter() < t_end:
        idx = torch.randint(0, 4096, (a.batch,), device=dev); train_step(model, opt, scaler, x[idx], y[idx])
    torch.cuda.synchronize(); pm.read(); t0 = time.perf_counter(); n = 0
    while time.perf_counter() - t0 < a.seconds:
        idx = torch.randint(0, 4096, (a.batch,), device=dev); train_step(model, opt, scaler, x[idx], y[idx]); n += 1
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    t_end_wall = time.time()
    W, _, U = pm.read()
    print(f"BENCH model={a.model} batch={a.batch} frozen={a.freeze} units={len(units)} img_s={n*a.batch/dt:.1f} "
          f"step_ms={1000*dt/n:.2f} watts={W:.1f} util={U:.1f} "
          f"mem_gb={torch.cuda.max_memory_allocated()/2**30:.3f} "
          f"start={t_end_wall - dt:.2f} end={t_end_wall:.2f}", flush=True)

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["resnet18", "mobilenet_v2"], default="resnet18")
    ap.add_argument("--mode", choices=["vanilla", "fixed", "tuner"], default="vanilla")
    ap.add_argument("--epochs", type=int, default=40, help="training budget in all-layer epochs")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--target", type=float, default=0.94)
    ap.add_argument("--freeze", type=int, default=5, help="fixed/bench: units to freeze")
    ap.add_argument("--freeze-at", type=int, default=20, help="fixed: epoch to start freezing")
    ap.add_argument("--compensate", action="store_true", help="fixed: add extra steps using psi")
    ap.add_argument("--freeze-after", type=float, default=1.0, help="tuner: earliest progress (epochs) to freeze")
    ap.add_argument("--psi-form", choices=["paper", "code"], default="paper")
    ap.add_argument("--stats-every", type=int, default=10)
    ap.add_argument("--speed", default=None, help="profile CSV for the tuner")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--warmup", type=float, default=15)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--out", default="results/vanilla.csv")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    model, units = build_model(a.model)
    model = model.to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
    scaler = torch.amp.GradScaler("cuda")
    os.makedirs("results", exist_ok=True)
    if a.profile:
        return profile(model, units, opt, scaler, a, dev)
    if a.bench:
        return bench(model, units, opt, scaler, a, dev)

    (xtr, ytr), (xte, yte) = load_cifar(dev)
    step_time = {}
    if a.mode == "tuner":
        path = a.speed or f"results/profile_{a.model}_b{a.batch}.csv"
        if not os.path.exists(path) and a.model == "resnet18":
            path = "results/profile_resnet18.csv"
        step_time = {int(r["frozen_units"]): float(r["step_time"]) for r in csv.DictReader(open(path))}
    E = a.epochs
    lr_at = lambda p: a.lr * p if p < 1 else 0.5 * a.lr * (1 + math.cos(math.pi * min(1, (p - 1) / (E - 1))))
    spe = len(xtr) // a.batch
    var = [None] * len(units)
    progress, train_time, energy, tta, ep = 0.0, 0.0, 0.0, None, 0
    base = os.path.splitext(a.out)[0]
    f = open(a.out, "w", newline=""); w = csv.writer(f)
    w.writerow(["epoch", "mode", "frozen_units", "psi", "progress", "epoch_time_s", "train_time_s",
                "test_acc", "lr", "watts", "energy_kj"])
    fv = open(base + "_unitvar.csv", "w", newline=""); wv = csv.writer(fv)
    wv.writerow(["epoch", "unit", "var", "sqr"])
    pm = PowerMeter()

    while progress < E and ep < 2 * E:
        if a.mode == "vanilla":
            l = 0
        elif a.mode == "fixed":
            l = a.freeze if ep >= a.freeze_at else 0
        else:   # tuner: Eq. 15, maximise effective progress = psi * throughput
            l = 0 if progress < a.freeze_after else max(
                step_time, key=lambda k: psi(var, k, a.psi_form) * a.batch / step_time[k])
        p_now = psi(var, l, a.psi_form) if (a.mode == "tuner" or a.compensate) else 1.0

        model.train(); set_frozen(units, l)
        perm = torch.randperm(len(xtr), device=dev)
        sv, ss, n = [0.0] * len(units), [0.0] * len(units), [0] * len(units)
        torch.cuda.synchronize(); pm.read(); t0 = time.perf_counter()
        for k in range(spe):
            idx = perm[k * a.batch:(k + 1) * a.batch]
            for g in opt.param_groups: g["lr"] = lr_at(progress)
            x, y = augment(xtr[idx].float()), ytr[idx]
            if k % a.stats_every == 0:
                v, s = stats_step(model, units, opt, scaler, x, y)
                if v is not None:
                    for i in range(len(units)):
                        if v[i] is not None:
                            sv[i] += v[i]; ss[i] += s[i]; n[i] += 1
            else:
                train_step(model, opt, scaler, x, y)
            progress += p_now / spe
            if progress >= E:
                break
        torch.cuda.synchronize(); et = time.perf_counter() - t0; train_time += et
        watts, joules, _ = pm.read(); energy += joules
        ep += 1
        for i in range(len(units)):
            if n[i]:
                var[i] = sv[i] / n[i]
                wv.writerow([ep, i, f"{var[i]:.6g}", f"{ss[i] / n[i]:.6g}"])
        acc = evaluate(model, xte, yte)
        if tta is None and acc >= a.target: tta = train_time
        w.writerow([ep, a.mode, l, round(p_now, 4), round(progress, 3), round(et, 2), round(train_time, 1),
                    round(acc, 4), round(lr_at(progress), 5), round(watts, 1), round(energy / 1000, 2)])
        f.flush(); fv.flush()
        print(f"epoch {ep:3d}  frozen {l}  psi {p_now:.3f}  progress {progress:5.2f}  {et:5.1f} s"
              f"  total {train_time/60:5.1f} min  {watts:5.1f} W  {energy/1000:6.1f} kJ  acc {acc:.4f}")
    f.close(); fv.close()
    print("time to", a.target, "accuracy:", f"{tta/60:.1f} min" if tta else "not reached",
          f"| total energy {energy/1000:.1f} kJ")

if __name__ == "__main__":
    main()