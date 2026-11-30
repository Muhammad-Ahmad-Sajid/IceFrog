import { useMemo, useState } from "react";
import { useRun, num, fmt, parseKV, predictedKept } from "../api.js";
import { RunBar, Console, Read, Field } from "./ui.jsx";
import { heat } from "../telemetry.jsx";

/* ================================================================ 3 · two jobs on one GPU (Novelty 2) */
export function ShareExp({ data, busy, onDone }) {
  const configs = useMemo(() => {
    const m = new Map();
    (data.pairs || []).forEach((r) => ["a", "b"].forEach((s) => {
      const key = `${r[s + "_model"]}|${r[s + "_batch"]}|${r[s + "_frozen"]}`;
      if (!m.has(key)) m.set(key, { key, model: r[s + "_model"], batch: +r[s + "_batch"], frozen: +r[s + "_frozen"], util: num(r[s + "_solo_util"]), img: num(r[s + "_solo_img_s"]) });
    }));
    return [...m.values()].sort((a, b) => a.util - b.util);
  }, [data]);
  const [ka, setA] = useState(null), [kb, setB] = useState(null);
  const A = configs.find((c) => c.key === ka) || configs[0];
  const B = configs.find((c) => c.key === kb) || configs[1] || configs[0];
  const [res, setRes] = useState({});
  const [phase, setPhase] = useState("");
  const run = useRun("pair", {
    onLine: (line) => {
      const side = line.startsWith("[A]") ? "A" : line.startsWith("[B]") ? "B" : null;
      if (side && line.includes("BENCH")) setRes((r) => ({ ...r, [side]: parseKV(line) }));
      if (/warm/i.test(line)) setPhase("warming up");
      if (/measur/i.test(line)) setPhase("measuring");
    },
    onDone,
  });
  const fit = useRun("fit", { onDone });
  const rows = [["A", A, B], ["B", B, A]].map(([side, c, o]) => ({
    side, c, measured: res[side] && c ? num(res[side].img_s) / c.img : NaN, predicted: c && o ? predictedKept(c.util, o.util) : NaN,
  }));
  const desc = (c) => `${c.model === "mobilenet_v2" ? "MobileNetV2" : "ResNet-18"} · batch ${c.batch} · ${c.frozen} frozen · ${fmt(c.util, 0)}% busy alone`;
  if (!configs.length) return <div className="exp"><div className="empty">Needs results/pairs2.csv (the solo speeds). Run python pair.py once.</div></div>;
  const shareA = A && B ? A.util / (A.util + B.util) : 0.5;
  return (
    <div className="exp">
      <div className="exp-intro">
        <h3>Two training jobs share this GPU. Who slows down, and by how much?</h3>
        <p>IceFrog assumes a shared job keeps 0.9 of its speed. We measured 21 pairs: they keep 0.40–0.80, and the partner's GPU load decides it. Our model predicts it before the jobs start; then both run together for 25 s.</p>
      </div>
      <div className="exp-row">
        <div className="exp-ctl">
          {[["job A", A, setA], ["job B", B, setB]].map(([lab, c, set]) => (
            <Field key={lab} label={lab}>
              <select className="lsel" value={c.key} disabled={run.running} onChange={(e) => { set(e.target.value); setRes({}); }}>
                {configs.map((x) => <option key={x.key} value={x.key}>{desc(x)}</option>)}
              </select>
            </Field>
          ))}
          <RunBar run={run} busy={busy || fit.running} label="RUN TOGETHER" eta="≈ 1 min (25 s warm-up + 25 s measured)" onStart={() => { setRes({}); setPhase("starting"); run.start({ a: { model: A.model, batch: A.batch, frozen: A.frozen }, b: { model: B.model, batch: B.batch, frozen: B.frozen } }); }} />
          <Console run={run} height={110} />
        </div>
        <div className="exp-viz">
          <div className={`timeslice ${run.running ? "on" : ""}`} style={{ "--a": shareA }}>
            <div className="lane"><span className="mono">A</span><div className="kernels a" /></div>
            <div className="lane"><span className="mono">B</span><div className="kernels b" /></div>
            <div className="ts-cap mono">{run.running ? `both jobs on the GPU · ${phase}` : "kernels from both jobs interleave on the same streaming multiprocessors"}</div>
          </div>
          <div className="keptbars">
            {rows.map((r) => (
              <div key={r.side} className="kb">
                <span className="kv">job {r.side} · speed kept</span>
                {[["paper 0.9", 0.9, "#ff9157"], ["our model", r.predicted, "#c8f031"], ["measured now", r.measured, "#f1f1ee"]].map(([n, v, col]) => (
                  <div key={n} className="kbr">
                    <span className="mono">{n}</span>
                    <i><em style={{ width: Number.isFinite(v) ? `${v * 100}%` : 0, background: col }} /></i>
                    <b className="mono">{Number.isFinite(v) ? fmt(v, 2) : "–"}</b>
                  </div>
                ))}
                <span className="mono err">{Number.isFinite(r.measured) ? `error · model ${fmt(Math.abs(r.predicted - r.measured), 2)} vs 0.9 ${fmt(Math.abs(0.9 - r.measured), 2)}` : ""}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
      <Playground data={data} fit={fit} busy={busy || run.running} />
    </div>
  );
}

/** The slowdown model as a map, with every measured pair on it, and a button to refit it. */
function Playground({ data, fit, busy }) {
  const [own, setOwn] = useState(60), [other, setOther] = useState(90);
  const pts = (data.pairs || []).flatMap((r) => ["a", "b"].map((s) => {
    const o = s === "a" ? "b" : "a";
    return { own: num(r[s + "_solo_util"]), other: num(r[o + "_solo_util"]), kept: num(r[s + "_kept"]) };
  })).filter((p) => Number.isFinite(p.kept));
  const G = 20, S = 260;
  const col = (k) => heat(1 - Math.max(0, Math.min(1, (k - 0.3) / 0.7)));
  const ev = data.slowdown_eval || [];
  return (
    <div className="play">
      <div>
        <h4>Predictor playground</h4>
        <p className="note">kept = 0.997 − 0.043 · own load − 0.528 · partner load, fitted on our measured pairs.</p>
        <Field label={`own GPU load alone · ${own}%`}><input type="range" min="0" max="100" value={own} onChange={(e) => setOwn(+e.target.value)} /></Field>
        <Field label={`partner's GPU load alone · ${other}%`}><input type="range" min="0" max="100" value={other} onChange={(e) => setOther(+e.target.value)} /></Field>
        <div className="reads">
          <Read k="our model" v={fmt(predictedKept(own, other), 2)} accent />
          <Read k="IceFrog assumes" v="0.90" />
        </div>
        {ev.length > 0 && (
          <table className="mini mono"><tbody>
            {ev.map((r, i) => <tr key={i}><td>{r.model || r.name || Object.values(r)[0]}</td><td>{fmt(num(r.mae ?? r.MAE ?? Object.values(r)[1]), 3)}</td></tr>)}
          </tbody></table>
        )}
        <div className="fitbox">
          <RunBar run={fit} busy={busy} label="RETRAIN PREDICTOR" eta="fit_slowdown.py · a few seconds" onStart={() => fit.start()} />
          {(fit.running || fit.done) && <Console run={fit} height={90} />}
        </div>
      </div>
      <svg viewBox={`0 0 ${S + 40} ${S + 40}`} className="map">
        {Array.from({ length: G * G }, (_, i) => {
          const gx = i % G, gy = Math.floor(i / G);
          const k = predictedKept(((gx + 0.5) / G) * 100, (1 - (gy + 0.5) / G) * 100);
          return <rect key={i} x={30 + (gx * S) / G} y={(gy * S) / G} width={S / G + 0.5} height={S / G + 0.5} fill={col(k)} opacity=".55" />;
        })}
        {pts.map((p, i) => <circle key={i} cx={30 + (p.own / 100) * S} cy={(1 - p.other / 100) * S} r="5" fill={col(p.kept)} stroke="#111" strokeWidth="1.5" />)}
        <circle cx={30 + (own / 100) * S} cy={(1 - other / 100) * S} r="9" fill="none" stroke="#fff" strokeWidth="2.5" />
        <text x={30 + S / 2} y={S + 26} textAnchor="middle" className="ax">own load alone →</text>
        <text x="12" y={S / 2} textAnchor="middle" className="ax" transform={`rotate(-90 12 ${S / 2})`}>partner load →</text>
      </svg>
    </div>
  );
}
