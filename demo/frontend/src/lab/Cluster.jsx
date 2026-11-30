import { useRef, useState } from "react";
import { useRun, fmt, pct } from "../api.js";
import { RunBar, Console, Read, Seg, Field } from "./ui.jsx";

const POLICIES = [["simple_icefrog", "IceFrog"], ["lucid", "Lucid"], ["optimus", "Optimus"], ["simple_pollux", "Pollux"]];
const SAVED = { simple_icefrog: "out_icefrog", lucid: "out_lucid", optimus: "out_optimus", simple_pollux: "out_pollux" };
const JOB_RE = /^\s*([\w.\-/]+):\s*\[epoch\s+([\d.]+)\].*?\[placement\s*\(([^)]*)\)\](?:.*?\[frozen\s+([^\]]*)\])?/;
const NODES = 12, PER = 4;

function hue(name) {
  let h = 0;
  for (const c of name) h = Math.imul(h ^ c.charCodeAt(0), 16777619) >>> 0;
  return Math.round(((h % 1000) / 1000) * 360);
}

/* ================================================================ 4 · 48-GPU cluster in the authors' simulator */
export function ClusterExp({ data, busy, onDone }) {
  const [policy, setPolicy] = useState("simple_icefrog");
  const [load, setLoad] = useState("1.0");
  const [lam, setLam] = useState(0);
  const [n2, setN2] = useState("authors");
  const [st, setSt] = useState({ t: 0, done: 0, active: 0, jct: NaN, jobs: [], hist: [] });
  const step = useRef({ jobs: [] });
  const run = useRun("sim", {
    show: (l) => !JOB_RE.test(l),
    onLine: (line) => {
      const t = line.match(/SIMULATOR TIME:\s*(\d+)/);
      if (t) {
        const jobs = step.current.jobs;
        step.current = { jobs: [] };
        const v = +t[1];
        setSt((s) => ({ ...s, t: v, jobs: jobs.length || s.t === 0 ? jobs : s.jobs, hist: [...s.hist, { t: v, active: s.active, done: s.done }].slice(-400) }));
        return;
      }
      const j = line.match(JOB_RE);
      if (j) {
        const g = (j[3].match(/\d+/g) || []).reduce((a, b) => a + +b, 0);
        step.current.jobs.push({ name: j[1], epoch: +j[2], gpus: g, frozen: j[4] ? parseFloat(j[4]) || 0 : 0 });
        return;
      }
      const a = line.match(/Active jobs:\s*(\d+)/), d = line.match(/Completed jobs:\s*(\d+)/), q = line.match(/Average JCT:\s*([\d.]+)/);
      if (a) { const v = +a[1]; setSt((s) => ({ ...s, active: v })); }
      if (d) { const v = +d[1]; setSt((s) => ({ ...s, done: Math.max(s.done, v) })); }
      if (q) { const v = +q[1] / 3600; setSt((s) => ({ ...s, jct: v })); }
    },
    onDone,
  });
  const ice = policy === "simple_icefrog";
  const total = (data.workload_jobs || {})[load] || 0;
  const result = run.result?.summary;
  const live = result ? result.per_workload_h["workload-1"] ?? result.mean_h : NaN;
  const savedKey = !ice || (lam === 0 && n2 === "authors") ? (load === "1.0" ? SAVED[policy] : null)
    : n2 === "authors" ? (load === "1.0" ? `eco_l${lam}` : load === "2.0" ? `eco2x_l${lam}` : null) : null;
  const saved = savedKey ? (data.sims || {})[savedKey] : null;
  const savedW1 = saved ? saved.per_workload_h["workload-1"] : NaN;
  const ref = (data.sims || {})[load === "1.0" ? "eco_l0" : load === "2.0" ? "eco2x_l0" : ""];
  const cells = layout(st.jobs);
  const hmax = Math.max(1, total, ...st.hist.map((h) => Math.max(h.active, h.done)));
  return (
    <div className="exp">
      <div className="exp-intro">
        <h3>The authors' simulator schedules a 48-GPU cluster, live on this laptop</h3>
        <p>12 nodes × 4 GPUs, the paper's job traces. Choose the scheduler, turn on EcoFrog (Novelty 1, energy weight λE) or the measured sharing slowdown (Novelty 2). The live run uses workload 1, so it is compared with workload 1 of the saved run.</p>
      </div>
      <div className="exp-row">
        <div className="exp-ctl">
          <Field label="scheduler"><Seg disabled={run.running} options={POLICIES} value={policy} onChange={setPolicy} /></Field>
          <Field label="job load"><Seg disabled={run.running} options={[["1.0", "1×"], ["2.0", "2×"], ["4.0", "4×"]].filter(([l]) => !data.workload_jobs || data.workload_jobs[l] || l === "1.0")} value={load} onChange={setLoad} /></Field>
          {ice && <Field label="Novelty 1 · EcoFrog energy weight λE"><Seg disabled={run.running} options={[0, 0.1, 0.3, 1, 3].map((v) => [v, v === 0 ? "off" : v])} value={lam} onChange={setLam} /></Field>}
          {ice && <Field label="Novelty 2 · sharing slowdown"><Seg disabled={run.running} options={[["authors", "authors' model"], ["const", "measured · assume 0.9"], ["learned", "measured · ours"]]} value={n2} onChange={setN2} /></Field>}
          <RunBar run={run} busy={busy} label="SIMULATE" eta={policy === "lucid" ? "≈ 1 min" : "≈ 2–5 min"} onStart={() => {
            step.current = { jobs: [] };
            setSt({ t: 0, done: 0, active: 0, jct: NaN, jobs: [], hist: [] });
            run.start({ policy, load, lambda_e: ice ? lam : 0, truth: ice && n2 !== "authors" ? "measured" : "authors", belief: n2 === "learned" ? "learned" : "const" });
          }} />
          <Console run={run} height={110} />
        </div>
        <div className="exp-viz">
          <div className="cluster">
            {Array.from({ length: NODES }, (_, n) => (
              <div key={n} className="node">
                <span className="mono">n{n + 1}</span>
                {Array.from({ length: PER }, (_, g) => {
                  const c = cells[n * PER + g];
                  return (
                    <div key={g} className={`gcell ${c.length ? "busy" : ""} ${c.length > 1 ? "shared" : ""} ${c.some((j) => j.frozen > 0) ? "frozen" : ""}`}
                      title={c.map((j) => `${j.name} · epoch ${fmt(j.epoch, 1)}${j.frozen ? ` · frozen ${j.frozen}` : ""}`).join("\n")}
                      style={c.length ? { "--h1": hue(c[0].name), "--h2": hue((c[1] || c[0]).name) } : undefined} />
                  );
                })}
              </div>
            ))}
          </div>
          <div className="legend mono"><span><i className="busyk" />job</span><span><i className="sharedk" />two jobs share a GPU</span><span><i className="frozenk" />job with frozen layers</span><span>jobs packed in order for display</span></div>
          <div className="reads">
            <Read k="simulated time" v={`${fmt(st.t / 3600, 1)} h`} />
            <Read k="jobs running" v={st.active} />
            <Read k="jobs finished" v={total ? `${st.done} / ${total}` : st.done} accent />
            <Read k="avg job time so far" v={Number.isFinite(st.jct) ? `${fmt(st.jct, 3)} h` : "–"} />
          </div>
          <svg viewBox="0 0 600 70" className="spark" preserveAspectRatio="none">
            {st.hist.length > 1 && <>
              <path d={st.hist.map((h, i) => `${i ? "L" : "M"}${(i / (st.hist.length - 1)) * 600} ${70 - (h.active / hmax) * 66}`).join("")} stroke="#9fd8c8" fill="none" strokeWidth="2" vectorEffect="non-scaling-stroke" />
              <path d={st.hist.map((h, i) => `${i ? "L" : "M"}${(i / (st.hist.length - 1)) * 600} ${70 - (h.done / hmax) * 66}`).join("")} stroke="#c8f031" fill="none" strokeWidth="2" vectorEffect="non-scaling-stroke" />
            </>}
          </svg>
          <div className="legend mono"><span><i style={{ background: "#9fd8c8" }} />running</span><span><i className="l" />finished</span><span>over simulated time</span></div>
          <div className="verdict">
            <Read k="avg job time · this run" v={Number.isFinite(live) ? `${fmt(live, 3)} h` : "–"} accent />
            <Read k={savedKey ? `saved run (${savedKey}) · workload 1` : "no saved run with these settings"} v={Number.isFinite(savedW1) ? `${fmt(savedW1, 3)} h` : "–"} />
            <Read k="match" v={Number.isFinite(live) && Number.isFinite(savedW1) ? (Math.abs(live - savedW1) < 0.0005 ? "identical ✓" : pct(live / savedW1 - 1)) : "–"} />
            {ice && lam > 0 && result?.energy_kwh != null && <Read k="cluster energy" v={`${fmt(result.energy_kwh, 1)} kWh${ref?.energy_per_workload?.["workload-1"] ? ` · ${pct(result.energy_kwh / ref.energy_per_workload["workload-1"] - 1)} vs λE off` : ""}`} />}
          </div>
        </div>
      </div>
    </div>
  );
}

/** Pack the jobs onto the 48 GPUs in order; past 48 GPUs the remaining jobs share GPUs (shown split). */
function layout(jobs) {
  const cells = Array.from({ length: NODES * PER }, () => []);
  let i = 0;
  for (const j of jobs) {
    for (let k = 0; k < Math.max(1, j.gpus); k++) {
      const c = cells[i % cells.length];
      if (c.length < 2) c.push(j);
      i++;
    }
  }
  return cells;
}
