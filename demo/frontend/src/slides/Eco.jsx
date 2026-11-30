import { useMemo, useState } from "react";
import { Chart, Line, Legend } from "../charts/Chart.jsx";
import { fmt, pct, reach } from "../api.js";
import { Empty } from "./common.jsx";

function sweep(sims, prefix) {
  const pts = Object.entries(sims || {}).filter(([k]) => k.startsWith(prefix) && /^[\d.]+$/.test(k.slice(prefix.length)) && sims[k].energy_kwh != null)
    .map(([k, s]) => ({ lam: +k.slice(prefix.length), h: s.mean_h, e: s.energy_kwh })).sort((a, b) => a.lam - b.lam);
  const b = pts.find((p) => p.lam === 0);
  return b ? pts.map((p) => ({ ...p, dt: p.h / b.h - 1, de: p.e / b.e - 1 })) : [];
}

export function EcoFrog({ data }) {
  const s1 = useMemo(() => sweep(data.sims, "eco_l"), [data]);
  const s2 = useMemo(() => sweep(data.sims, "eco2x_l"), [data]);
  const lams = [...new Set([...s1, ...s2].map((p) => p.lam))].sort((a, b) => a - b);
  const [sel, setSel] = useState(0.3);
  const pick = (s) => s.find((p) => p.lam === sel);
  const all = [...s1, ...s2];
  const train = useMemo(() => ["vanilla", "vanilla_s1", "tuner_after20", "tuner_after20_s1"].filter((n) => data.runs?.[n])
    .map((n) => ({ n, r: reach(data.runs[n], 0.93) })).filter((x) => x.r && Number.isFinite(x.r.kj)), [data]);
  return (
    <>
      <div className="bgword" style={{ right: -30, bottom: -40 }}>WATTS</div>
      <div className="row z" style={{ gap: 10 }}><span className="tag fill rise">Novelty 1 · EcoFrog</span><span className="tag rise">energy term added to IceShare</span></div>
      <div className="row z" style={{ marginTop: 14, gap: 44, alignItems: "flex-start" }}>
        <div className="col" style={{ gap: 12 }}>
          <h2 className="hx h3 rise" style={{ "--d": ".1s" }}>Less energy, <span className="lime">when GPUs are spare.</span></h2>
          <p className="small rise" style={{ "--d": ".15s", margin: 0, color: "var(--mist)" }}>λE 0.1–0.3 at load 1×: 3–4% less energy with no slower jobs. At load 2× every GPU is already busy, so there is little to save.</p>
          {all.length ? (
            <div className="rise" style={{ "--d": ".2s" }}>
              <Chart w={800} h={500} x={{ domain: [Math.min(-0.03, ...all.map((p) => p.dt)), Math.max(0.05, ...all.map((p) => p.dt)) * 1.1], fmt: (t) => pct(t, 0), label: "AVERAGE JOB TIME VS ICEFROG (λE = 0)" }}
                y={{ domain: [Math.min(...all.map((p) => p.de)) * 1.15, 0.01], fmt: (t) => pct(t, 0), label: "CLUSTER ENERGY VS ICEFROG" }}>
                {({ x, y }) => (
                  <>
                    <line x1={x(0)} x2={x(0)} y1={0} y2={y.range()[0]} stroke="currentColor" opacity={0.35} strokeDasharray="4 6" />
                    <line x1={0} x2={x.range()[1]} y1={y(0)} y2={y(0)} stroke="currentColor" opacity={0.35} strokeDasharray="4 6" />
                    {[[s1, "#c8f031", "1×"], [s2, "#9fd8c8", "2×"]].map(([s, c, L], k) => s.length > 0 && (
                      <g key={L}>
                        <Line x={x} y={y} pts={s.map((p) => [p.dt, p.de])} color={c} width={4} curve={false} delay={0.3 + k * 0.6} />
                        {s.map((p, i) => (
                          <g key={p.lam} className="pop" style={{ "--d": `${0.8 + k * 0.6 + i * 0.1}s` }}>
                            <circle cx={x(p.dt)} cy={y(p.de)} r={p.lam === sel ? 13 : 8} fill={c} stroke="#111311" strokeWidth={3} />
                            {(k === 0 || p.lam === sel) && <text x={x(p.dt) + 14} y={y(p.de) - 12} fill={c} fontWeight={700}>λ {p.lam}</text>}
                          </g>
                        ))}
                      </g>
                    ))}
                  </>
                )}
              </Chart>
              <Legend items={[{ label: "load 1× (spare GPUs)", color: "#c8f031" }, { label: "load 2× (busy cluster)", color: "#9fd8c8" }]} />
            </div>
          ) : <Empty>No EcoFrog sweep yet (eco_l0 … eco_l3 folders in simulator-artifact).</Empty>}
        </div>
        <div className="col rise" style={{ "--d": ".3s", flex: "0 0 470px", gap: 12 }}>
          <span className="kv">Energy weight <span style={{ textTransform: "none" }}>λE</span></span>
          <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
            {lams.map((v) => <button key={v} className={`btn ${sel === v ? "on" : ""}`} onClick={() => setSel(v)}>{v}</button>)}
          </div>
          <table className="tbl">
            <thead><tr><th>Load</th><th>Job time</th><th>Energy</th></tr></thead>
            <tbody>
              {[["1×", pick(s1)], ["2×", pick(s2)]].map(([L, p]) => (
                <tr key={L}><td>{L}</td><td className="num">{p ? pct(p.dt) : "–"}</td><td className="num">{p ? pct(p.de) : "–"}</td></tr>
              ))}
            </tbody>
          </table>
          <div className="card" style={{ padding: "14px 18px" }}>
            <b>How it works</b>
            <div className="small" style={{ color: "var(--mist)", marginTop: 4, fontSize: 14.5 }}>GPU power = idle + busy share × utilisation (shape measured on our GPU: 13.6 W idle, ≈ 70 W busy). IceShare is penalised for options that need more energy per unit of progress, such as extra GPUs a job cannot use well.</div>
          </div>
          {train.length > 0 && (
            <div className="card" style={{ padding: "14px 18px" }}>
              <b>On our GPU: energy to reach 93%</b>
              <table className="tbl compact" style={{ marginTop: 6 }}><tbody>
                {train.map(({ n, r }) => <tr key={n}><td>{n}</td><td className="num">{fmt(r.kj, 1)} kJ</td><td className="num">{fmt(r.min, 1)} min</td></tr>)}
              </tbody></table>
            </div>
          )}
          
        </div>
      </div>
    </>
  );
}
