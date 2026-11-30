import { useMemo, useState } from "react";
import { Chart, Line, HLine, Legend } from "../charts/Chart.jsx";
import { useRun, num, reach, fmt } from "../api.js";
import { LiveConsole, RunButtons, Empty } from "./common.jsx";

/* ================================================================ Fig. 5: speed and power vs frozen units */
const PROFILE_RE = /frozen\s+(\d+)\/(\d+)\s+step\s+([\d.]+)\s+ms\s+([\d.]+)\s+img\/s\s+([\d.]+)\s+W\s+util\s+([\d.]+)%/;

export function Profile({ data, reload }) {
  const saved = useMemo(() => {
    const p = data.profiles || {};
    const key = ["profile_resnet18_b256", "profile_resnet18"].find((k) => p[k]?.length) || Object.keys(p)[0];
    return (key ? p[key] : []).map((r) => ({ l: num(r.frozen_units), L: num(r.units_total), ms: num(r.step_time) * 1000, w: num(r.watts), util: num(r.util) }));
  }, [data]);
  const [live, setLive] = useState(null);
  const run = useRun("profile", {
    onLine: (line) => {
      const m = line.match(PROFILE_RE);
      if (m) setLive((rows) => [...(rows || []), { l: +m[1], L: +m[2], ms: +m[3], w: +m[5], util: +m[6] }]);
    },
    onDone: () => reload(),
  });
  const rows = live && live.length ? live : saved;
  const first = rows[0], last = rows[rows.length - 1];
  const jPer = (r) => (r.w * r.ms) / 1000;
  return (
    <>
      <div className="bgword" style={{ right: -40, top: 20 }}>FROZEN</div>
      <div className="row z" style={{ gap: 56, alignItems: "flex-start" }}>
        <div className="col" style={{ width: 470, gap: 20 }}>
          <span className="tag fill rise">Paper Fig. 5 · measured on our RTX 4050</span>
          <h2 className="hx h3 rise" style={{ "--d": ".1s" }}>Freezing makes each step <span className="lime">faster.</span></h2>
          <p className="lede rise" style={{ "--d": ".2s" }}>ResNet18, batch 256. Frozen units skip their backward pass. Each step gets shorter, but the forward pass still runs, so the gain flattens out.</p>
          <div className="row rise" style={{ "--d": ".3s", gap: 26 }}>
            <div className="col" style={{ gap: 4 }}><span className="kv">step time</span><span className="readout lime" style={{ fontSize: 38 }}>{first && last ? `${fmt(first.ms, 0)} → ${fmt(last.ms, 0)} ms` : "–"}</span></div>
            <div className="col" style={{ gap: 4 }}><span className="kv">energy per step</span><span className="readout" style={{ fontSize: 38 }}>{first && last ? `${fmt(jPer(first), 1)} → ${fmt(jPer(last), 1)} J` : "–"}</span></div>
          </div>
          <p className="small rise" style={{ "--d": ".35s", color: "var(--mist)", margin: 0 }}>
            Power stays about the same ({first ? fmt(first.w, 0) : "–"} → {last ? fmt(last.w, 0) : "–"} W). Energy falls because steps are shorter. This is what Novelty 1 builds on.
          </p>
          <div className="rise" style={{ "--d": ".4s" }}><RunButtons run={run} onStart={() => { setLive([]); run.start(); }} label="Measure live" tag="≈ 2 MIN" /></div>
          <div className="rise" style={{ "--d": ".45s" }}><LiveConsole run={run} height={120} /></div>
        </div>
        <div className="col rise" style={{ "--d": ".2s", flex: 1 }}>
          {rows.length ? (
            <>
              <Chart key={rows.length} w={900} h={470} x={{ type: "band", domain: rows.map((r) => r.l), label: `UNITS FROZEN (OF ${rows[0].L})` }}
                y={{ domain: [0, Math.max(...rows.map((r) => r.ms)) * 1.1], label: "STEP TIME (MS)" }}>
                {({ x, y, ih }) => rows.map((r, i) => (
                  <g key={r.l}>
                    <rect className="grow" style={{ "--d": `${0.1 + i * 0.07}s` }} x={x(r.l)} y={y(r.ms)} width={x.bandwidth()} height={ih - y(r.ms)} rx={8}
                      fill={i === 0 ? "var(--ice)" : "var(--lime)"} />
                    <text className="fade" style={{ "--d": `${0.6 + i * 0.07}s` }} x={x(r.l) + x.bandwidth() / 2} y={y(r.ms) - 8} textAnchor="middle" fill="currentColor" fontWeight={700}>{fmt(r.ms, 0)}</text>
                  </g>
                ))}
              </Chart>
              <Chart w={900} h={190} m={{ t: 10, r: 24, b: 40, l: 64 }} x={{ type: "band", domain: rows.map((r) => r.l) }}
                y={{ domain: [0, Math.max(...rows.map(jPer)) * 1.15], ticks: 3, label: "J / STEP" }}>
                {({ x, y }) => <Line x={(v) => x(v) + x.bandwidth() / 2} y={y} pts={rows.map((r) => [r.l, jPer(r)])} color="var(--amber)" dots delay={0.5} />}
              </Chart>
            </>
          ) : <Empty>No profile yet. Press “Measure live” (or run python train.py --profile).</Empty>}
        </div>
      </div>
    </>
  );
}

/* ================================================================ Fig. 3a: which units are still learning */
export function Variance({ data }) {
  const runName = Object.keys(data.unitvar || {}).find((k) => k === "vanilla") || Object.keys(data.unitvar || {})[0];
  const series = useMemo(() => {
    const rows = runName ? data.unitvar[runName] : [];
    const by = {};
    rows.forEach((r) => { (by[r.unit] ||= []).push([num(r.epoch), num(r.var)]); });
    return Object.entries(by).map(([u, pts]) => { pts.sort((a, b) => a[0] - b[0]); const v0 = pts[0][1]; return { u: +u, pts: pts.map(([e, v]) => [e, v / v0]) }; })
      .sort((a, b) => a.u - b.u);
  }, [data, runName]);
  const maxE = Math.max(1, ...series.flatMap((s) => s.pts.map((p) => p[0])));
  const [ep, setEp] = useState(Math.round(maxE / 2));
  // ψ(l) at the chosen epoch, from the raw (unnormalised) variances: paper Eq. 3
  const psiBars = useMemo(() => {
    const rows = runName ? data.unitvar[runName].filter((r) => num(r.epoch) === ep) : [];
    const v = rows.sort((a, b) => num(a.unit) - num(b.unit)).map((r) => num(r.var));
    const tot = v.reduce((a, b) => a + b, 0);
    return v.slice(0, Math.max(0, v.length - 1)).map((_, l) => ({ l, psi: l === 0 ? 1 : v.slice(l).reduce((a, b) => a + b, 0) / tot }));
  }, [data, runName, ep]);
  const color = (u, n) => `color-mix(in srgb, var(--ice) ${100 - (u / Math.max(1, n - 1)) * 100}%, var(--lime))`;
  return (
    <>
      <span className="tag rise z">Paper Fig. 3a · frozen penalty ψ (Eq. 3)</span>
      <div className="row z" style={{ marginTop: 18, gap: 48 }}>
        <div className="col" style={{ flex: 1, gap: 14 }}>
          <h2 className="hx h3 rise" style={{ "--d": ".1s" }}>Which layers are <span className="lime">still learning?</span></h2>
          <p className="lede rise" style={{ "--d": ".2s", maxWidth: "40em" }}>Gradient variance of each unit, measured during our vanilla run, relative to epoch 1. A unit whose variance has dropped has stopped changing much, so freezing it costs little.</p>
          {series.length ? (
            <div className="rise" style={{ "--d": ".25s" }}>
              <Chart w={860} h={460} x={{ domain: [1, maxE], label: "EPOCH" }} y={{ type: "log", domain: [Math.min(...series.flatMap((s) => s.pts.map((p) => p[1]))) * 0.8, 2], nice: false, ticks: 4, fmt: (t) => (t >= 1 ? t : t.toPrecision(1)), label: "VARIANCE / EPOCH 1" }}>
                {({ x, y }) => (
                  <>
                    {series.map((s) => <Line key={s.u} x={x} y={y} pts={s.pts} color={color(s.u, series.length)} width={3} delay={0.2 + s.u * 0.08} />)}
                    <line x1={x(ep)} x2={x(ep)} y1={0} y2={y.range()[0]} stroke="var(--lime)" strokeDasharray="6 6" opacity={0.7} />
                  </>
                )}
              </Chart>
              <Legend items={[{ label: "unit 1 · input side", color: "var(--ice)" }, { label: `unit ${series.length} · output side`, color: "var(--lime)" }]} />
            </div>
          ) : <Empty>No gradient-variance file yet (results/vanilla_unitvar.csv comes from python train.py --mode vanilla).</Empty>}
        </div>
        <div className="col rise" style={{ "--d": ".3s", width: 470, gap: 14, paddingTop: 10 }}>
          <span className="kv">ψ if the first ℓ units are frozen at epoch {ep}</span>
          <label className="ctl">Epoch <b>{ep}</b><input type="range" min={1} max={maxE} value={ep} onChange={(e) => setEp(+e.target.value)} /></label>
          {psiBars.length ? (
            <Chart w={470} h={380} m={{ t: 16, r: 10, b: 50, l: 50 }} x={{ type: "band", domain: psiBars.map((b) => b.l), label: "ℓ = UNITS FROZEN" }} y={{ domain: [0, 1], ticks: 5 }}>
              {({ x, y, ih }) => psiBars.map((b) => (
                <rect key={`${ep}-${b.l}`} className="grow" style={{ "--d": `${b.l * 0.04}s` }} x={x(b.l)} y={y(b.psi)} width={x.bandwidth()} height={ih - y(b.psi)} rx={6}
                  fill={b.psi > 0.9 ? "var(--lime)" : b.psi > 0.75 ? "var(--amber)" : "var(--warn)"} />
              ))}
            </Chart>
          ) : null}
          <p className="small" style={{ margin: 0, color: "var(--mist)" }}>ψ near 1: almost no learning signal is lost. 1/ψ − 1 is how many extra steps freezing should cost. Lime ≥ 0.9, amber ≥ 0.75, orange below.</p>
        </div>
      </div>
    </>
  );
}

/* ================================================================ time to accuracy */
const RUN_STYLE = {
  vanilla: ["Vanilla (seed 0)", "var(--paper)"], vanilla_s1: ["Vanilla (seed 1)", "var(--ice-mid)"],
  tuner_after20: ["Tuner, freeze from half (seed 0)", "var(--lime)"], tuner_after20_s1: ["Tuner, freeze from half (seed 1)", "#9fd8c8"],
  tuner: ["Tuner, may freeze early (paper ψ)", "var(--warn)"], tuner_codepsi: ["Tuner, may freeze early (code ψ)", "var(--amber)"],
  fixed50: ["Fixed 5 units from ep. 20, no ψ", "#b9a7ee"], fixed50_psi: ["Fixed 5 units from ep. 20, with ψ", "#7fb0ea"],
  live_tuner: ["Live tuner run", "#e98a6b"], live_vanilla: ["Live vanilla run", "#e7d6a8"],
};
const DEFAULT_ON = ["vanilla", "vanilla_s1", "tuner_after20", "tuner_after20_s1", "tuner"];

export function TimeToAccuracy({ data }) {
  const names = Object.keys(data.runs || {}).sort((a, b) => Object.keys(RUN_STYLE).indexOf(a) - Object.keys(RUN_STYLE).indexOf(b));
  const [on, setOn] = useState(() => new Set(names.filter((n) => DEFAULT_ON.includes(n)).length ? DEFAULT_ON : names.slice(0, 4)));
  const label = (n) => (RUN_STYLE[n] || [n])[0];
  const color = (n, i) => (RUN_STYLE[n] || [n, `hsl(${i * 47},60%,65%)`])[1];
  const shown = names.filter((n) => on.has(n));
  const tmax = Math.max(1, ...shown.flatMap((n) => data.runs[n].map((r) => num(r.train_time_s) / 60)));
  const base = data.runs.vanilla ? reach(data.runs.vanilla, 0.93) : null;
  return (
    <>
      <span className="tag rise z">Time to accuracy · ResNet18 on CIFAR10 · our GPU</span>
      <h2 className="hx h3 rise z" style={{ marginTop: 16, "--d": ".1s" }}>When you freeze <span className="lime">matters most.</span></h2>
      <div className="row z" style={{ marginTop: 14, gap: 34, alignItems: "flex-start" }}>
        <div className="col rise" style={{ "--d": ".2s", gap: 10 }}>
          {shown.length ? (
            <Chart key={shown.join()} w={820} h={520} x={{ domain: [0, tmax], label: "TRAINING TIME (MIN)" }} y={{ domain: [0.85, 0.95], nice: false, fmt: (t) => `${(t * 100).toFixed(0)}%`, label: "TEST ACCURACY" }}>
              {({ x, y }) => (
                <>
                  <HLine x={x} y={y} value={0.93} label="TARGET 93%" color="var(--lime)" dash="4 8" />
                  {shown.map((n, i) => <Line key={n} x={x} y={y} pts={data.runs[n].map((r) => [num(r.train_time_s) / 60, Math.max(0.85, num(r.test_acc))])} color={color(n, i)} width={3.5} delay={0.2 + i * 0.25} curve={false} />)}
                </>
              )}
            </Chart>
          ) : <Empty>No training runs found in results/.</Empty>}
          <div className="row" style={{ flexWrap: "wrap", gap: 8, maxWidth: 820 }}>
            {names.map((n, i) => (
              <button key={n} className={`btn ${on.has(n) ? "on" : ""}`} style={on.has(n) ? { background: color(n, i), borderColor: color(n, i), color: "var(--ink)" } : {}}
                onClick={() => setOn((s) => { const t = new Set(s); t.has(n) ? t.delete(n) : t.add(n); return t; })}>{n}</button>
            ))}
          </div>
        </div>
        <div className="col rise" style={{ "--d": ".3s", flex: 1, gap: 12 }}>
          <table className="tbl compact">
            <thead><tr><th>Run</th><th>Final</th><th>→ 93%</th><th>Speedup</th><th>Energy</th></tr></thead>
            <tbody>
              {names.map((n) => {
                const rows = data.runs[n], r93 = reach(rows, 0.93);
                const sp = r93 && base ? base.min / r93.min : NaN;
                return (
                  <tr key={n} className={sp > 1.03 ? "best" : ""}>
                    <td style={{ fontSize: 12.5, lineHeight: 1.25 }}>{label(n)}</td>
                    <td className="num">{fmt(num(rows[rows.length - 1].test_acc) * 100, 2)}%</td>
                    <td className="num">{r93 ? `${fmt(r93.min, 1)} min` : "never"}</td>
                    <td className="num">{Number.isFinite(sp) ? `${fmt(sp, 2)}×` : "–"}</td>
                    <td className="num">{r93 && Number.isFinite(r93.kj) ? `${fmt(r93.kj, 1)} kJ` : "–"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="small" style={{ margin: 0, color: "var(--mist)" }}>
            Freezing from mid-training reaches 93% about 1.09× sooner (two seeds). Letting the tuner freeze from epoch 2 never reaches 93%: the accuracy lost early is not recovered by ψ's extra steps. The paper reports 1.2–2.1× for this model.
          </p>
        </div>
      </div>
    </>
  );
}

/* ================================================================ live layer tuner */
const EPOCH_RE = /epoch\s+(\d+)\s+frozen\s+(\d+)\s+psi\s+([\d.]+)\s+progress\s+([\d.]+)\s+([\d.]+)\s+s\s+total\s+([\d.]+)\s+min\s+([\d.]+)\s+W\s+([\d.]+)\s+kJ\s+acc\s+([\d.]+)/;

export function LiveTuner({ reload }) {
  const [epochs, setEpochs] = useState(8);
  const [after, setAfter] = useState(4);
  const [mode, setMode] = useState("tuner");
  const [pts, setPts] = useState([]);
  const run = useRun("tuner", {
    onLine: (line) => {
      const m = line.match(EPOCH_RE);
      if (m) setPts((p) => [...p, { ep: +m[1], frozen: +m[2], psi: +m[3], sec: +m[5], min: +m[6], w: +m[7], kj: +m[8], acc: +m[9] }]);
    },
    onDone: () => reload(),
  });
  const last = pts[pts.length - 1];
  const maxEp = Math.max(epochs + 2, ...pts.map((p) => p.ep));
  return (
    <>
      <div className="bgword" style={{ right: -30, bottom: -40 }}>LIVE</div>
      <div className="row z" style={{ gap: 48, alignItems: "flex-start" }}>
        <div className="col" style={{ width: 460, gap: 18 }}>
          <span className="tag fill rise">Live · layer tuner on this laptop</span>
          <h2 className="hx h3 rise" style={{ "--d": ".1s" }}>Watch it decide <span className="lime">what to freeze.</span></h2>
          <p className="lede rise" style={{ "--d": ".2s" }}>Each epoch the tuner measures gradient variance, computes ψ for every option and freezes the number of units with the highest ψ × speed (Eq. 15). A short run, so accuracy stays low.</p>
          <div className="row rise" style={{ "--d": ".3s", gap: 10 }}>
            {["tuner", "vanilla"].map((m) => <button key={m} className={`btn ${mode === m ? "on" : ""}`} onClick={() => setMode(m)} disabled={run.running}>{m}</button>)}
          </div>
          <label className="ctl rise" style={{ "--d": ".35s" }}>Epochs <b>{epochs}</b> (≈ {Math.round(epochs * 17 / 60 + 0.7)} min)
            <input type="range" min={4} max={20} value={epochs} disabled={run.running} onChange={(e) => { setEpochs(+e.target.value); setAfter((a) => Math.min(a, +e.target.value - 1)); }} /></label>
          <label className="ctl rise" style={{ "--d": ".4s", opacity: mode === "tuner" ? 1 : 0.4 }}>May freeze from epoch <b>{after}</b>
            <input type="range" min={1} max={epochs - 1} value={after} disabled={run.running || mode !== "tuner"} onChange={(e) => setAfter(+e.target.value)} /></label>
          <div className="rise" style={{ "--d": ".45s" }}><RunButtons run={run} onStart={() => { setPts([]); run.start({ mode, epochs, freeze_after: after }); }} label="Train live" tag="RESNET18" /></div>
        </div>
        <div className="col rise" style={{ "--d": ".2s", flex: 1, gap: 12 }}>
          <div className="row" style={{ gap: 30 }}>
            {[["epoch", last ? `${last.ep}` : "–"], ["frozen units", last ? `${last.frozen} / 10` : "–"], ["ψ", last ? fmt(last.psi, 3) : "–"],
              ["accuracy", last ? `${fmt(last.acc * 100, 1)}%` : "–"], ["power", last ? `${fmt(last.w, 0)} W` : "–"], ["energy", last ? `${fmt(last.kj, 1)} kJ` : "–"]].map(([k, v]) => (
              <div key={k} className="col" style={{ gap: 4 }}><span className="kv">{k}</span><span className="readout" style={{ fontSize: 40 }}>{v}</span></div>
            ))}
          </div>
          <Chart w={900} h={380} x={{ domain: [0, maxEp], label: "EPOCH" }} y={{ domain: [0, 1], fmt: (t) => `${Math.round(t * 100)}%` }}>
            {({ x, y, ih }) => (
              <>
                {pts.map((p) => (
                  <rect key={"f" + p.ep} className="grow" x={x(p.ep) - 14} width={28} y={y(p.frozen / 10)} height={ih - y(p.frozen / 10)} rx={6} fill="var(--ice)" opacity={0.85} />
                ))}
                <Line key={"a" + pts.length} x={x} y={y} pts={pts.map((p) => [p.ep, p.acc])} color="var(--lime)" width={4} dots delay={0} curve={false} />
                <Line key={"p" + pts.length} x={x} y={y} pts={pts.map((p) => [p.ep, p.psi])} color="var(--amber)" width={3} dash="8 6" delay={0} curve={false} />
              </>
            )}
          </Chart>
          <Legend items={[{ label: "test accuracy", color: "var(--lime)" }, { label: "ψ", color: "var(--amber)", dash: true }, { label: "share of units frozen", color: "var(--ice)" }]} />
          <LiveConsole run={run} height={110} />
        </div>
      </div>
    </>
  );
}
