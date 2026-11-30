import { useMemo, useState } from "react";
import { Chart, Line, HLine, Legend } from "../charts/Chart.jsx";
import { useRun, num, fmt, pct, parseKV, predictedKept } from "../api.js";
import { LiveConsole, RunButtons, Empty } from "./common.jsx";

/** One sample per job in a pair: own utilisation, partner utilisation, speed kept. */
function samples(pairs) {
  const out = [];
  (pairs || []).forEach((r, i) => {
    const ok = !("overlap" in r) || num(r.overlap) >= 0.9;
    [["a", "b"], ["b", "a"]].forEach(([me, ot]) => out.push({
      pair: i, ok, my: num(r[`${me}_solo_util`]), other: num(r[`${ot}_solo_util`]), kept: num(r[`${me}_kept`]),
      label: `${r[`${me}_model`]} b${r[`${me}_batch`]} f${r[`${me}_frozen`]}`,
    }));
  });
  return out;
}
const mae = (pred, ys) => ys.reduce((a, y, i) => a + Math.abs(pred[i] - y), 0) / ys.length;

/* ================================================================ measured slowdown */
export function SharingMeasured({ data }) {
  const all = useMemo(() => samples(data.pairs), [data]);
  const good = all.filter((s) => s.ok);
  const errs = useMemo(() => {
    const ev = data.slowdown_eval || [];
    if (ev.length) {   // cross-validated numbers from fit_slowdown.py
      const y = ev.map((r) => num(r.kept));
      const mean = y.reduce((a, b) => a + b, 0) / y.length;
      return [
        ["Paper: always 0.9", mae(ev.map(() => 0.9), y)],
        ["Best single constant", mae(ev.map(() => mean), y)],
        ["Our formula (2 utilisations)", mae(ev.map((r) => predictedKept(num(r.my_util) * 100, num(r.other_util) * 100)), y)],
        ["Our random forest (unseen pairs)", mae(ev.map((r) => num(r.pred_forest)), y)],
      ];
    }
    if (!good.length) return [];
    const y = good.map((s) => s.kept), mean = y.reduce((a, b) => a + b, 0) / y.length;
    return [["Paper: always 0.9", mae(good.map(() => 0.9), y)], ["Best single constant", mae(good.map(() => mean), y)],
      ["Our formula (2 utilisations)", mae(good.map((s) => predictedKept(s.my, s.other)), y)]];
  }, [data, good]);
  const best = Math.min(...errs.map((e) => e[1]));
  return (
    <>
      <div className="bgword" style={{ left: -20, bottom: -30 }}>SHARED</div>
      <span className="tag rise z">Novelty 2 · measured on our GPU · {good.length / 2} valid pairs</span>
      <div className="row z" style={{ marginTop: 16, gap: 44, alignItems: "flex-start" }}>
        <div className="col" style={{ gap: 12 }}>
          <h2 className="hx h3 rise" style={{ "--d": ".1s" }}>The paper assumes 0.9. <span className="lime">We never saw it.</span></h2>
          {good.length ? (
            <div className="rise" style={{ "--d": ".2s" }}>
              <Chart w={800} h={520} x={{ domain: [30, 100], label: "PARTNER'S GPU UTILISATION WHEN ALONE (%)" }} y={{ domain: [0.3, 1], label: "SPEED THIS JOB KEEPS" }}>
                {({ x, y }) => (
                  <>
                    <HLine x={x} y={y} value={0.9} label="PAPER: ALWAYS 0.9" />
                    <Line x={x} y={y} pts={[[30, predictedKept(40, 30)], [100, predictedKept(40, 100)]]} color="var(--lime)" width={3} curve={false} delay={0.8} />
                    <Line x={x} y={y} pts={[[30, predictedKept(97, 30)], [100, predictedKept(97, 100)]]} color="var(--lime)" width={3} dash="3 6" curve={false} delay={0.8} />
                    {all.filter((s) => !s.ok).map((s, i) => <circle key={"x" + i} className="fade" cx={x(s.other)} cy={y(Math.min(1, s.kept))} r={6} fill="none" stroke="currentColor" opacity={0.3} />)}
                    {good.map((s, i) => (
                      <circle key={i} className="pop" style={{ "--d": `${0.3 + i * 0.02}s` }} cx={x(s.other)} cy={y(s.kept)} r={8}
                        fill={s.my < 70 ? "#9fd8c8" : "#f1f1ee"} stroke="#111311" strokeWidth={2}><title>{`${s.label}: kept ${s.kept}`}</title></circle>
                    ))}
                  </>
                )}
              </Chart>
              <Legend items={[{ label: "light job (own util < 70%)", color: "#9fd8c8" }, { label: "heavy job", color: "#f1f1ee" },
                { label: "our formula, light job", color: "var(--lime)" }, { label: "excluded: windows did not overlap", color: "rgba(241,241,238,.3)" }]} />
            </div>
          ) : <Empty>No results/pairs2.csv yet: run python pair.py.</Empty>}
        </div>
        <div className="col rise" style={{ "--d": ".3s", flex: "0 0 470px", gap: 14, paddingTop: 8 }}>
          <span className="kv">Prediction error (mean absolute)</span>
          <table className="tbl">
            <tbody>
              {errs.map(([n, e]) => (
                <tr key={n} className={e === best ? "best" : ""}><td>{n}</td><td className="num">{fmt(e, 3)}</td></tr>
              ))}
            </tbody>
          </table>
          {errs.length > 0 && <div className="readout lime">{fmt(errs[0][1] / best, 0)}× more accurate</div>}
          <div className="card" style={{ padding: "16px 18px" }}>
            <span className="kv">our formula</span>
            <div className="mono" style={{ fontSize: 17, marginTop: 8, lineHeight: 1.5 }}>kept = 0.997<br />− 0.043 × own utilisation<br />− 0.528 × partner's utilisation</div>
          </div>
          <p className="small" style={{ margin: 0, color: "var(--mist)" }}>The partner's load decides your slowdown, your own load hardly does. That explains the uneven pairs: a light job next to a heavy one loses most of its speed.</p>
        </div>
      </div>
    </>
  );
}

/* ================================================================ live pair */
export function LivePair({ data }) {
  const configs = useMemo(() => {
    const m = new Map();
    (data.pairs || []).forEach((r) => ["a", "b"].forEach((s) => {
      const key = `${r[s + "_model"]}|${r[s + "_batch"]}|${r[s + "_frozen"]}`;
      if (!m.has(key)) m.set(key, { key, model: r[s + "_model"], batch: +r[s + "_batch"], frozen: +r[s + "_frozen"], util: num(r[s + "_solo_util"]), img: num(r[s + "_solo_img_s"]) });
    }));
    return [...m.values()].sort((a, b) => a.util - b.util);
  }, [data]);
  const [a, setA] = useState(null), [b, setB] = useState(null);
  const light = configs.filter((c) => c.frozen > 0);
  const A = configs.find((c) => c.key === a) || light[0] || configs[0];
  const B = configs.find((c) => c.key === b) || light[1] || configs[Math.min(1, configs.length - 1)];
  const [res, setRes] = useState({});
  const run = useRun("pair", {
    onLine: (line) => {
      const side = line.startsWith("[A]") ? "A" : line.startsWith("[B]") ? "B" : null;
      if (side && line.includes("BENCH")) setRes((r) => ({ ...r, [side]: parseKV(line) }));
    },
  });
  const desc = (c) => (c ? `${c.model} · batch ${c.batch} · ${c.frozen} frozen · ${fmt(c.util, 0)}% busy alone` : "");
  const rows = [A, B].map((c, i) => {
    const side = i ? "B" : "A", other = i ? A : B, r = res[side];
    return { side, c, measured: r && c ? num(r.img_s) / c.img : NaN, predicted: c && other ? predictedKept(c.util, other.util) : NaN };
  });
  const overlap = res.A && res.B ? (Math.min(+res.A.end, +res.B.end) - Math.max(+res.A.start, +res.B.start)) / 25 : NaN;
  if (!configs.length) return <><span className="tag z">Novelty 2 · live</span><div className="z" style={{ marginTop: 30 }}><Empty>Needs results/pairs2.csv for the solo speeds. Run python pair.py first.</Empty></div></>;
  return (
    <>
      <div className="row z" style={{ gap: 50, alignItems: "flex-start" }}>
        <div className="col" style={{ width: 520, gap: 16 }}>
          <span className="tag fill rise">Live · two jobs, one GPU</span>
          <h2 className="hx h3 rise" style={{ "--d": ".1s" }}>Predict it, <span className="lime">then measure it.</span></h2>
          <p className="lede rise" style={{ "--d": ".2s" }}>Pick two training jobs. Our model predicts how much speed each keeps before they start. Then both run together on this GPU for 25 seconds.</p>
          {[["Job A", a ?? A?.key, setA], ["Job B", b ?? B?.key, setB]].map(([lab, val, set], i) => (
            <label key={lab} className="ctl rise" style={{ "--d": `${0.3 + i * 0.05}s` }}>{lab}
              <select className="sel" value={val} disabled={run.running} onChange={(e) => { set(e.target.value); setRes({}); }}>
                {configs.map((c) => <option key={c.key} value={c.key}>{desc(c)}</option>)}
              </select>
            </label>
          ))}
          <div className="rise" style={{ "--d": ".4s" }}>
            <RunButtons run={run} onStart={() => { setRes({}); run.start({ a: { model: A.model, batch: A.batch, frozen: A.frozen }, b: { model: B.model, batch: B.batch, frozen: B.frozen } }); }} label="Run together" tag="≈ 1 MIN" />
          </div>
          <div className="rise" style={{ "--d": ".45s" }}><LiveConsole run={run} height={130} /></div>
        </div>
        <div className="col rise" style={{ "--d": ".25s", flex: 1, gap: 14 }}>
          <Chart key={JSON.stringify(res) + a + b} w={860} h={500} x={{ type: "band", domain: ["A", "B"], fmt: (s) => `JOB ${s}` }} y={{ domain: [0, 1], label: "SPEED KEPT (VS ALONE)" }}>
            {({ x, y, ih }) => rows.map((r) => {
              const bw = x.bandwidth() / 3;
              const bars = [["0.9", 0.9, "#ff9157"], ["model", r.predicted, "#c8f031"], ["measured", r.measured, "#f1f1ee"]];
              return bars.map(([n, v, col], j) => Number.isFinite(v) && (
                <g key={r.side + n}>
                  <rect className="grow" style={{ "--d": `${j * 0.12}s` }} x={x(r.side) + j * bw + 6} width={bw - 12} y={y(v)} height={ih - y(v)} rx={8} fill={col} />
                  <text className="fade" style={{ "--d": `${0.5 + j * 0.12}s` }} x={x(r.side) + j * bw + bw / 2} y={y(v) - 10} textAnchor="middle" fill="currentColor" fontWeight={700}>{fmt(v, 2)}</text>
                </g>
              ));
            })}
          </Chart>
          <Legend items={[{ label: "paper's assumption", color: "#ff9157" }, { label: "our prediction", color: "#c8f031" }, { label: "measured just now", color: "#f1f1ee" }]} />
          <div className="row" style={{ gap: 30 }}>
            {rows.map((r) => (
              <div key={r.side} className="col" style={{ gap: 4 }}>
                <span className="kv">job {r.side} error · model vs 0.9</span>
                <span className="readout" style={{ fontSize: 36 }}>{Number.isFinite(r.measured) ? `${fmt(Math.abs(r.predicted - r.measured), 2)} vs ${fmt(Math.abs(0.9 - r.measured), 2)}` : "–"}</span>
              </div>
            ))}
            <div className="col" style={{ gap: 4 }}><span className="kv">windows overlapped</span><span className="readout" style={{ fontSize: 36, color: overlap < 0.9 ? "var(--warn)" : undefined }}>{Number.isFinite(overlap) ? `${Math.round(Math.min(1, overlap) * 100)}%` : "–"}</span></div>
          </div>
        </div>
      </div>
    </>
  );
}

/* ================================================================ Novelty 2 inside the scheduler */
const GROUPS = [
  ["1×", { const: "out_n2_const", learned: "out_n2_learned", noshare: "out_n2_noshare" }],
  ["2×", { const: "n2x2_const", learned: "n2x2_learned", rule: "n2x2_rule", noshare: "n2x2_noshare" }],
  ["4×", { const: "n2x4_const", learned: "n2x4_learned", rule: "n2x4_rule", noshare: "n2x4_noshare" }],
];
const VARIANT = { learned: ["IceFrog believes our model", "#c8f031"], rule: ["…and our model decides who may share", "#9fd8c8"], noshare: ["no GPU sharing at all", "#ff9157"] };

export function SharingScheduler({ data }) {
  const sims = data.sims || {};
  const bars = GROUPS.flatMap(([load, g]) => {
    const base = sims[g.const];
    return Object.entries(g).filter(([k]) => k !== "const").map(([k, f]) => ({ load, k, v: base && sims[f] ? sims[f].mean_h / base.mean_h - 1 : NaN }));
  }).filter((b) => Number.isFinite(b.v));
  const loads = GROUPS.map((g) => g[0]).filter((l) => bars.some((b) => b.load === l));
  return (
    <>
      <span className="tag rise z">Novelty 2 · inside the authors' simulator · 48 GPUs</span>
      <div className="row z" style={{ marginTop: 16, gap: 44, alignItems: "flex-start" }}>
        <div className="col" style={{ gap: 12 }}>
          <h2 className="hx h3 rise" style={{ "--d": ".1s" }}>Better prediction, <span className="lime">same schedule.</span></h2>
          {bars.length ? (
            <div className="rise" style={{ "--d": ".2s" }}>
              <Chart w={800} h={500} x={{ type: "band", domain: loads, fmt: (l) => `LOAD ${l}`, padding: 0.18 }} y={{ domain: [Math.min(-0.03, ...bars.map((b) => b.v)), Math.max(0.08, ...bars.map((b) => b.v))], fmt: (t) => pct(t, 0), label: "AVG JOB TIME VS ICEFROG WITH 0.9" }}>
                {({ x, y }) => {
                  const ks = ["learned", "rule", "noshare"];
                  return (
                    <>
                      <line x1={0} x2={x.range()[1]} y1={y(0)} y2={y(0)} stroke="currentColor" strokeWidth={2} opacity={0.6} />
                      {bars.map((b, i) => {
                        const bw = x.bandwidth() / ks.length, xx = x(b.load) + ks.indexOf(b.k) * bw + 6;
                        return (
                          <g key={b.load + b.k}>
                            <rect className="grow" style={{ "--d": `${0.1 + i * 0.06}s`, transformOrigin: b.v >= 0 ? "50% 100%" : "50% 0" }} x={xx} width={bw - 12}
                              y={Math.min(y(b.v), y(0))} height={Math.abs(y(b.v) - y(0))} rx={6} fill={VARIANT[b.k][1]} />
                            <text className="fade" style={{ "--d": `${0.6 + i * 0.06}s` }} x={xx + (bw - 12) / 2} y={b.v >= 0 ? y(b.v) - 8 : y(b.v) + 20} textAnchor="middle" fill="currentColor" fontWeight={700}>{pct(b.v)}</text>
                          </g>
                        );
                      })}
                    </>
                  );
                }}
              </Chart>
              <Legend items={Object.values(VARIANT).map(([l, c]) => ({ label: l, color: c }))} />
            </div>
          ) : <Empty>No Novelty 2 simulator runs found (out_n2_*, n2x2_*, n2x4_* folders in simulator-artifact).</Empty>}
        </div>
        <div className="col rise" style={{ "--d": ".3s", flex: "0 0 470px", gap: 12, paddingTop: 8 }}>
          <p className="small" style={{ margin: 0, color: "var(--mist)", fontSize: 17 }}>The simulated reality uses our measured slowdown. Then we change only what IceFrog <i>believes</i>. Bars above zero mean slower jobs than the paper's IceFrog.</p>
          {[["Prediction improved", "15× lower error than 0.9."], ["Scheduling did not", "All our variants are within about ±1.5% of the paper's IceFrog: noise."],
            ["Why", "With light jobs (≤ 55% busy) sharing still pays at high load, even at the real 0.68. So 0.9 already leads to the right choice: share."],
            ["Sharing itself matters", "Switching it off makes jobs 6.7% slower at load 4×. The paper's Fig. 10(d) shows the same trend."]].map(([h, p], i) => (
            <div key={h} className="card" style={{ padding: "12px 16px" }}><b>{h}</b><div className="small" style={{ color: "var(--mist)", marginTop: 4 }}>{p}</div></div>
          ))}
        </div>
      </div>
    </>
  );
}
