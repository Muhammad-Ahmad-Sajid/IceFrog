import { useEffect, useState } from "react";
import { Tag } from "./common.jsx";

const TEAM = "Mohsin Saeed · Zawar Fahim · Hamza Sami · Asad Akmal · Ahmad Sajid";

/* ---------------------------------------------------------------- 1 · title */
export function Title({ data, reload }) {
  const [k, setK] = useState(0);   // number of frozen slabs, cycles like freezing during training
  useEffect(() => {
    let t = 0;
    const id = setInterval(() => { t = (t + 1) % 10; setK(Math.max(0, Math.min(6, t - 1))); }, 900);
    return () => clearInterval(id);
  }, []);
  const n = {
    runs: Object.keys(data.runs || {}).length,
    prof: Object.keys(data.profiles || {}).length,
    pairs: (data.pairs || []).length,
    sims: Object.keys(data.sims || {}).length,
  };
  return (
    <>
      <div className="row z" style={{ justifyContent: "space-between", alignItems: "center" }}>
        <span className="tag rise">Live demo · what we built and measured</span>
        <button className="btn rise" style={{ "--d": ".1s" }} onClick={reload}>↻ reload results</button>
      </div>
      <div className="z" style={{ marginTop: 26, overflow: "hidden" }}>
        <h1 className="hx rise" style={{ fontSize: 240, lineHeight: 0.86, "--d": ".15s" }}>ICE<span className="lime">FROG</span></h1>
      </div>
      <div className="slabwrap">
        <div className="slabs">
          {Array.from({ length: 8 }, (_, i) => (
            <div key={i} className={`slab ${i < k ? "ice" : ""}`} style={{ transform: `translateZ(${i * (k > 0 ? 44 : 26)}px)` }} />
          ))}
        </div>
      </div>
      <div className="row z rise" style={{ "--d": ".35s", marginTop: 26, gap: 14, flexWrap: "wrap" }}>
        <Tag kind="fill">{n.runs} training runs</Tag>
        <Tag>{n.prof} GPU profiles</Tag>
        <Tag>{n.pairs} GPU-sharing pairs</Tag>
        <Tag>{n.sims} simulator runs</Tag>
        {!data.has_sim && <Tag kind="warn">simulator-artifact not found</Tag>}
      </div>
      <div className="torn" style={{ height: 270 }}>
        <div style={{ position: "absolute", left: 88, right: 88, bottom: 70, display: "flex", justifyContent: "space-between", alignItems: "flex-end", gap: 40 }}>
          <div className="col" style={{ gap: 12, maxWidth: 820 }}>
            <p className="hx" style={{ fontSize: 44 }}>Reproducing a layer-elastic GPU scheduler, then extending it</p>
            <p className="small mono" style={{ margin: 0, color: "var(--grey)" }}>Paper: Gao et al., IEEE TPDS 36(6), 2025 · everything here runs on one RTX 4050 Laptop GPU</p>
          </div>
          <div className="col" style={{ alignItems: "flex-end", gap: 10 }}>
            <span className="tag fill">Group 5</span>
            <p className="mono small" style={{ margin: 0, textAlign: "right", maxWidth: 420 }}>{TEAM}</p>
          </div>
        </div>
      </div>
    </>
  );
}

/* ---------------------------------------------------------------- 2 · scorecard */
const OK = [
  ["Layer-freezing trainer", "Our train.py: frozen penalty ψ (Eq. 3), layer tuner (Eq. 15), ψ-compensated steps, on a real GPU."],
  ["Paper Fig. 5 on our GPU", "Step time 84 → 31 ms as 8 of 10 units freeze (2.7×), sub-linear like the paper."],
  ["Cluster result, authors' simulator", "IceFrog 1.85× vs Lucid, 1.52× vs Optimus, 1.17× vs Pollux. Same order as the paper."],
  ["ψ compensation works", "Fixed freezing ends at 93.57% with ψ, 93.05% without."],
  ["Novelty 2: slowdown predictor", "30 job pairs measured. Learned model is 15× more accurate than the paper's fixed 0.9."],
  ["Novelty 1: EcoFrog", "Energy accounting + energy term in IceShare: 3–4% less energy at no time cost (load 1×)."],
];
const PART = [
  ["Layer-tuner speedup", "1.09× faster to 93% over two seeds. The paper reports 1.2–2.1×."],
  ["Gap to Pollux", "1.17× in the simulator, 1.51× in the paper."],
  ["EcoFrog at high load", "Load 2×: at most 1.6% less energy. It helps when GPUs are spare."],
];
const NO = [
  ["Freezing early", "Tuner froze at epoch 2 and never reached 93%. Extra steps did not recover accuracy."],
  ["Novelty 2 scheduling gain", "Better prediction, but no faster jobs (±1%): IceFrog's sharing choice is robust."],
  ["FreezeOut baselines", "The authors' tuned FreezeOut settings are not in their release."],
  ["Real multi-GPU runs", "One laptop GPU, so cluster numbers come from the simulator."],
];

export function Scorecard() {
  const col = (title, tag, cls, items, mark, d0) => (
    <div className="col" style={{ gap: 9, flex: 1 }}>
      <div className="row rise" style={{ alignItems: "center", gap: 10, "--d": `${d0}s` }}><span className={`tag ${tag}`}>{title}</span><span className="kv">{items.length}</span></div>
      {items.map(([h, p], i) => (
        <div key={h} className={`score ${cls}`} style={{ "--d": `${d0 + 0.12 * (i + 1)}s` }}>
          <div className="row" style={{ gap: 12, alignItems: "baseline" }}><span className="mark">{mark}</span><h3>{h}</h3></div>
          <p>{p}</p>
        </div>
      ))}
    </div>
  );
  return (
    <>
      <div className="bgword" style={{ left: -20, bottom: -30 }}>HONEST</div>
      <span className="tag rise z">Scorecard</span>
      <h2 className="hx h3 rise z" style={{ marginTop: 16, "--d": ".1s" }}>What we <span className="lime">achieved</span>, and what we didn't.</h2>
      <div className="row z" style={{ marginTop: 20, gap: 22, alignItems: "flex-start" }}>
        {col("Achieved", "fill", "ok", OK, "✓", 0.2)}
        {col("Partly", "amber", "part", PART, "≈", 0.5)}
        {col("Not achieved", "warn", "no", NO, "✗", 0.7)}
      </div>
    </>
  );
}

/* ---------------------------------------------------------------- what we built */
const BUILT = [
  ["On our GPU", "RTX 4050 Laptop · PyTorch", [
    ["train.py", "ResNet18/MobileNetV2 on CIFAR10, freezing by units, ψ (Eq. 3), layer tuner (Eq. 15), ψ-compensated steps, power and energy logging"],
    ["train.py --profile", "step time, power, utilisation and memory per frozen level (Fig. 5)"],
    ["pair.py", "two jobs on one GPU, checks their measuring windows overlap"],
    ["fit_slowdown.py", "learns the sharing slowdown, tested on unseen pairs"],
  ]],
  ["In the authors' simulator", "Zenodo release · 48-GPU cluster", [
    ["fix_numpy.py", "makes their code run on NumPy 2"],
    ["novelty2_patch*.py", "measured slowdown as reality, our model as belief, partner fix, learned share rule"],
    ["ecofrog_patch.py", "cluster energy accounting and the λE energy term in IceShare"],
    ["checks", "every patch is off by default: λE = 0 reproduces 0.345 h exactly"],
  ]],
  ["This demo", "FastAPI + React", [
    ["backend", "reads every result file and starts real runs on this laptop"],
    ["frontend", "draws every chart from those files, nothing typed in by hand"],
    ["live", "profile, layer tuner, a GPU-sharing pair and the simulator"],
  ]],
];

export function Built() {
  return (
    <>
      <span className="tag rise z">How our implementation reproduces the paper</span>
      <h2 className="hx h3 rise z" style={{ marginTop: 18, "--d": ".1s" }}>What we <span className="lime">built.</span></h2>
      <div className="row z" style={{ marginTop: 30, gap: 24, alignItems: "stretch" }}>
        {BUILT.map(([h, sub, items], k) => (
          <div key={h} className={`card rise ${k === 0 ? "hot" : ""}`} style={{ "--d": `${0.2 + k * 0.15}s`, flex: 1, display: "flex", flexDirection: "column", gap: 12 }}>
            <div><div className="hx" style={{ fontSize: 40 }}>{h}</div><div className="kv" style={{ marginTop: 6 }}>{sub}</div></div>
            {items.map(([f, d]) => (
              <div key={f}><div className="mono" style={{ fontWeight: 700, fontSize: 16 }}>{f}</div><div className="small" style={{ opacity: 0.85 }}>{d}</div></div>
            ))}
          </div>
        ))}
      </div>
    </>
  );
}

/* ---------------------------------------------------------------- lessons */
const FOUND = [
  ["Objective", "Paper Eq. 18 maximises the worst job's IceShare. The released code minimises the sum of 1/IceShare (Pollux style)."],
  ["Frozen penalty", "Paper: ψ = active / (frozen + active). Code: 1 − frozen / active, times Pollux's batch efficiency."],
  ["Sharing rule", "Paper: combined utilisation ≤ 100%. Code: each job's own utilisation ≤ 55%."],
  ["Simulated slowdown", "The simulator lets two 50% jobs share with no slowdown. We measured 0.78–0.80 for such a pair."],
  ["Partner bug", "To find a job's sharing partner, the code compares the job with itself, so it picks the first job in the list."],
  ["Release gaps", "NumPy 2 breaks it (np.int). Tuned FreezeOut file missing, so +FreezeOut baselines cannot run."],
];
const LEARNED = [
  ["94% is too close to the edge", "Our 40-epoch baseline lands either side of 94% by chance, so 93% is our main target."],
  ["Laptop heat matters", "GPU power fell from 72 W to 62 W over a 40-minute run, so energy needs repeats and cool-down."],
  ["One setting, 3.6× slower", "channels_last memory layout made the backward pass 5× slower on this GPU. We measured before trusting."],
  ["Time-slicing is zero-sum", "On a GPU one job already fills, two jobs each keep about 0.45 of their speed."],
];

export function Lessons() {
  return (
    <>
      <span className="tag rise z">What we found along the way</span>
      <h2 className="hx h3 rise z" style={{ marginTop: 18, "--d": ".1s" }}>The paper, its code, <span className="lime">and our laptop.</span></h2>
      <div className="row z" style={{ marginTop: 28, gap: 36, alignItems: "flex-start" }}>
        <div className="col" style={{ flex: 1.15, gap: 10 }}>
          <span className="kv rise" style={{ "--d": ".2s" }}>Differences and problems in the released code</span>
          {FOUND.map(([h, p], i) => (
            <div key={h} className="row rise" style={{ gap: 16, "--d": `${0.25 + i * 0.08}s` }}>
              <span className="mono" style={{ minWidth: 190, fontWeight: 700, color: "var(--lime)" }}>{h}</span>
              <span className="small" style={{ color: "var(--mist)" }}>{p}</span>
            </div>
          ))}
        </div>
        <div className="col" style={{ flex: 1, gap: 12 }}>
          <span className="kv rise" style={{ "--d": ".2s" }}>What we learned measuring on real hardware</span>
          {LEARNED.map(([h, p], i) => (
            <div key={h} className="card rise" style={{ "--d": `${0.35 + i * 0.1}s`, padding: "14px 18px" }}>
              <b style={{ fontSize: 18 }}>{h}</b>
              <div className="small" style={{ color: "var(--mist)", marginTop: 4 }}>{p}</div>
            </div>
          ))}
        </div>
      </div>
    </>
  );
}

/* ---------------------------------------------------------------- thanks */
export function Thanks() {
  return (
    <>
      <div className="bgword" style={{ right: -30, top: 40 }}>QUESTIONS</div>
      <span className="tag fill rise z">In one line</span>
      <h2 className="hx rise z" style={{ marginTop: 22, maxWidth: 1300, fontSize: 72, "--d": ".1s" }}>
        IceFrog's scheduler <span className="lime">reproduces.</span> Freezing early does not. Energy is a free win when GPUs are spare.
      </h2>
      <div className="torn" style={{ height: 250 }}>
        <div style={{ position: "absolute", left: 88, right: 88, bottom: 96, display: "flex", justifyContent: "space-between", alignItems: "flex-end" }}>
          <p className="hx" style={{ fontSize: 88 }}>Thank you. <span className="lime">Questions?</span></p>
          <p className="mono small" style={{ margin: 0, textAlign: "right", maxWidth: 420, color: "var(--grey)" }}>{TEAM}</p>
        </div>
      </div>
    </>
  );
}
