import { useState } from "react";
import { Chart, Legend } from "../charts/Chart.jsx";
import { useRun, fmt, pct } from "../api.js";
import { LiveConsole, RunButtons, Empty } from "./common.jsx";

const SCHED = [
  ["out_icefrog", "IceFrog", "#c8f031", null],
  ["out_pollux", "Pollux", "#9fd8c8", 1.51],
  ["out_optimus", "Optimus", "#c7cdd0", 1.84],
  ["out_lucid", "Lucid", "#f2c24e", 1.94],
];

/* ================================================================ reproduction of the cluster result */
export function ClusterResults({ data }) {
  const sims = data.sims || {};
  const rows = SCHED.filter(([f]) => sims[f]).map(([f, n, c, paper]) => ({ f, n, c, paper, h: sims[f].mean_h, per: sims[f].per_workload_h }));
  const ice = sims.out_icefrog?.mean_h;
  return (
    <>
      <div className="bgword" style={{ right: -30, bottom: -40 }}>FASTER</div>
      <span className="tag rise z">Paper Table VII · the authors' simulator, run on our laptop · 48 GPUs · load 1×</span>
      <div className="row z" style={{ marginTop: 16, gap: 48, alignItems: "flex-start" }}>
        <div className="col" style={{ gap: 14 }}>
          <h2 className="hx h2 rise" style={{ "--d": ".1s" }}>IceFrog <span className="lime">finishes first.</span></h2>
          {rows.length ? (
            <div className="rise" style={{ "--d": ".2s" }}>
              <Chart w={880} h={460} m={{ t: 10, r: 90, b: 50, l: 120 }} x={{ domain: [0, Math.max(...rows.map((r) => r.h)) * 1.1], label: "AVERAGE JOB COMPLETION TIME (HOURS)" }}
                y={{ type: "band", domain: rows.map((r) => r.n), padding: 0.3 }}>
                {({ x, y }) => rows.map((r, i) => (
                  <g key={r.f}>
                    <text x={-14} y={y(r.n) + y.bandwidth() / 2 + 6} textAnchor="end" fill="currentColor" fontSize={18} fontWeight={700}>{r.n}</text>
                    <rect className="growx" style={{ "--d": `${0.2 + i * 0.25}s` }} x={0} y={y(r.n)} height={y.bandwidth()} width={x(r.h)} rx={10} fill={r.c} />
                    <text className="fade" style={{ "--d": `${0.9 + i * 0.25}s` }} x={x(r.h) + 12} y={y(r.n) + y.bandwidth() / 2 + 6} fill="currentColor" fontSize={18} fontWeight={700}>{fmt(r.h, 3)} h</text>
                  </g>
                ))}
              </Chart>
              <p className="small" style={{ margin: 0, color: "var(--mist)" }}>Same 3 workloads for every scheduler (90 jobs each), the authors' own settings. Plain baselines: the tuned FreezeOut file was not released.</p>
            </div>
          ) : <Empty>No simulator results yet (simulator-artifact/out_icefrog, out_lucid, out_optimus, out_pollux).</Empty>}
        </div>
        <div className="col rise" style={{ "--d": ".35s", flex: 1, gap: 14 }}>
          <span className="kv">IceFrog's speedup · ours vs paper</span>
          {rows.filter((r) => r.paper).map((r, i) => (
            <div key={r.f} className="card" style={{ padding: "16px 20px", animationDelay: `${0.5 + i * 0.15}s` }}>
              <div className="row" style={{ justifyContent: "space-between", alignItems: "baseline" }}>
                <b style={{ fontSize: 20 }}>vs {r.n}</b>
                <span className="kv">paper {fmt(r.paper, 2)}×</span>
              </div>
              <div className="row" style={{ alignItems: "baseline", gap: 14, marginTop: 6 }}>
                <span className="readout lime" style={{ fontSize: 56 }}>{ice ? fmt(r.h / ice, 2) : "–"}×</span>
                <div className="bar-track" style={{ flex: 1 }}><div className="bar-fill" style={{ width: `${ice ? Math.min(100, (r.h / ice / r.paper) * 100) : 0}%` }} /></div>
              </div>
            </div>
          ))}
          <p className="small" style={{ margin: 0, color: "var(--mist)" }}>Same order as the paper. Lucid and Optimus fall inside the range of the paper's own simulator (Table VIII: 1.50–2.20×). The Pollux gap is smaller.</p>
        </div>
      </div>
    </>
  );
}

/* ================================================================ live simulator */
const POLICIES = [["simple_icefrog", "IceFrog"], ["lucid", "Lucid"], ["optimus", "Optimus"], ["simple_pollux", "Pollux"]];
const SAVED = { simple_icefrog: "out_icefrog", lucid: "out_lucid", optimus: "out_optimus", simple_pollux: "out_pollux" };

export function LiveSim({ data, reload }) {
  const [policy, setPolicy] = useState("simple_icefrog");
  const [load, setLoad] = useState("1.0");
  const [lam, setLam] = useState(0);
  const [truth, setTruth] = useState("authors");
  const [belief, setBelief] = useState("const");
  const [prog, setProg] = useState({ done: 0, t: 0, jct: NaN });
  const run = useRun("sim", {
    onLine: (line) => {
      const done = line.match(/Completed jobs:\s*(\d+)/);
      const t = line.match(/SIMULATOR TIME:\s*(\d+)/);
      const jct = line.match(/Average JCT:\s*([\d.]+)/);
      if (done) { const v = +done[1]; setProg((p) => ({ ...p, done: Math.max(p.done, v) })); }
      if (t) { const v = +t[1]; setProg((p) => ({ ...p, t: Math.max(p.t, v) })); }
      if (jct) { const v = +jct[1] / 3600; setProg((p) => ({ ...p, jct: v })); }
    },
    onDone: () => reload(),
  });
  const ice = policy === "simple_icefrog";
  const total = (data.workload_jobs || {})[load] || 90;
  const result = run.result?.summary;
  // the saved run with the same settings, to show the live run reproduces it
  const savedKey = load === "1.0" && truth === "authors"
    ? (ice && lam > 0 ? `eco_l${lam}` : !ice || lam === 0 ? SAVED[policy] : null)
    : load === "2.0" && ice && truth === "authors" ? `eco2x_l${lam}` : null;
  const saved = savedKey ? (data.sims || {})[savedKey] : null;
  const lamOpts = [0, 0.1, 0.3, 1, 3];
  return (
    <>
      <div className="row z" style={{ gap: 50, alignItems: "flex-start" }}>
        <div className="col" style={{ width: 520, gap: 16 }}>
          <span className="tag fill rise">Live · authors' cluster simulator</span>
          <h2 className="hx h3 rise" style={{ "--d": ".1s" }}>48 GPUs, <span className="lime">simulated now.</span></h2>
          <div className="col rise" style={{ "--d": ".2s", gap: 10 }}>
            <span className="kv">Scheduler</span>
            <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
              {POLICIES.map(([p, n]) => <button key={p} className={`btn ${policy === p ? "on" : ""}`} disabled={run.running} onClick={() => setPolicy(p)}>{n}</button>)}
            </div>
            <span className="kv">Job load</span>
            <div className="row" style={{ gap: 8 }}>
              {["1.0", "2.0"].map((l) => <button key={l} className={`btn ${load === l ? "on" : ""}`} disabled={run.running} onClick={() => setLoad(l)}>{l}×</button>)}
            </div>
            {ice && (
              <>
                <span className="kv">Novelty 1 · energy weight <span style={{ textTransform: "none" }}>λE</span></span>
                <div className="row" style={{ gap: 8 }}>
                  {lamOpts.map((v) => <button key={v} className={`btn ${lam === v ? "on" : ""}`} disabled={run.running} onClick={() => setLam(v)}>{v}</button>)}
                </div>
                <span className="kv">Novelty 2 · sharing slowdown</span>
                <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
                  <button className={`btn ${truth === "authors" ? "on" : ""}`} disabled={run.running} onClick={() => setTruth("authors")}>authors' model</button>
                  <button className={`btn ${truth === "measured" && belief === "const" ? "on" : ""}`} disabled={run.running} onClick={() => { setTruth("measured"); setBelief("const"); }}>measured · IceFrog assumes 0.9</button>
                  <button className={`btn ${truth === "measured" && belief === "learned" ? "on" : ""}`} disabled={run.running} onClick={() => { setTruth("measured"); setBelief("learned"); }}>measured · IceFrog uses ours</button>
                </div>
              </>
            )}
          </div>
          <div className="rise" style={{ "--d": ".3s" }}>
            <RunButtons run={run} onStart={() => { setProg({ done: 0, t: 0, jct: NaN }); run.start({ policy, load, lambda_e: ice ? lam : 0, truth: ice ? truth : "authors", belief }); }} label="Simulate" tag="≈ 1–5 MIN" />
          </div>
        </div>
        <div className="col rise" style={{ "--d": ".25s", flex: 1, gap: 18 }}>
          <div className="col" style={{ gap: 8 }}>
            <div className="row kv" style={{ justifyContent: "space-between", opacity: 1 }}><span>jobs finished (per workload)</span><span>{prog.done} / {total}</span></div>
            <div className="bar-track" style={{ height: 22 }}><div className="bar-fill" style={{ width: `${Math.min(100, (prog.done / total) * 100)}%` }} /></div>
          </div>
          <div className="row" style={{ gap: 40 }}>
            <div className="col" style={{ gap: 4 }}><span className="kv">simulated time</span><span className="readout">{fmt(prog.t / 3600, 1)} h</span></div>
            <div className="col" style={{ gap: 4 }}><span className="kv">running avg job time</span><span className="readout">{Number.isFinite(prog.jct) ? `${fmt(prog.jct, 3)} h` : "–"}</span></div>
            <div className="col" style={{ gap: 4 }}><span className="kv">final avg job time</span><span className="readout lime">{result ? `${fmt(result.mean_h, 3)} h` : "–"}</span></div>
            <div className="col" style={{ gap: 4 }}><span className="kv">cluster energy</span><span className="readout">{result?.energy_kwh != null ? `${fmt(result.energy_kwh, 1)} kWh` : "–"}</span></div>
          </div>
          <div className="card" style={{ padding: "14px 18px" }}>
            <span className="kv">Saved run with the same settings · workload 1</span>
            <div className="row" style={{ gap: 30, marginTop: 8, alignItems: "baseline" }}>
              <span className="readout" style={{ fontSize: 36 }}>{saved ? `${fmt(saved.per_workload_h["workload-1"] ?? saved.mean_h, 3)} h` : "none saved"}</span>
              {saved && result && (
                <span className="tag fill">{(() => { const sv = saved.per_workload_h["workload-1"] ?? saved.mean_h, lv = result.per_workload_h["workload-1"] ?? result.mean_h; return Math.abs(lv - sv) < 0.002 ? "reproduced exactly" : `differs by ${pct(lv / sv - 1)}`; })()}</span>
              )}
            </div>
          </div>
          <LiveConsole run={run} height={200} label="progress lines from simulator.py" />
        </div>
      </div>
    </>
  );
}
