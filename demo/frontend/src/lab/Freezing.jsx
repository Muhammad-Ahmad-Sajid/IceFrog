import { useMemo, useState } from "react";
import { useRun, num, fmt } from "../api.js";
import { useTelemetry } from "../telemetry.jsx";
import { RunBar, Console, Read, Seg, Field, UnitStrip } from "./ui.jsx";

const PROFILE_RE = /frozen\s+(\d+)\/(\d+)\s+step\s+([\d.]+)\s+ms\s+([\d.]+)\s+img\/s\s+([\d.]+)\s+W\s+util\s+([\d.]+)%/;
const EPOCH_RE = /epoch\s+(\d+)\s+frozen\s+(\d+)\s+psi\s+([\d.]+)\s+progress\s+([\d.]+)\s+([\d.]+)\s+s\s+total\s+([\d.]+)\s+min\s+([\d.]+)\s+W\s+([\d.]+)\s+kJ\s+acc\s+([\d.]+)/;

/* ================================================================ 1 · freezing makes a step faster */
export function FreezeExp({ data, busy, onDone }) {
  const { latest } = useTelemetry();
  const saved = useMemo(() => {
    const k = Object.keys(data.profiles || {})[0];
    return k ? data.profiles[k].map((r) => ({ f: num(r.frozen_units), ms: num(r.step_time) * 1000, img: num(r.throughput), w: num(r.watts), total: num(r.units_total) })) : [];
  }, [data]);
  const [live, setLive] = useState([]);
  const [view, setView] = useState(null);
  const run = useRun("profile", {
    onLine: (line) => {
      const m = line.match(PROFILE_RE);
      if (m) { const row = { f: +m[1], total: +m[2], ms: +m[3], img: +m[4], w: +m[5], util: +m[6] }; setLive((l) => [...l.filter((x) => x.f !== row.f), row]); }
    },
    onDone,
  });
  const total = live[0]?.total || saved[0]?.total || 10;
  const levels = Array.from({ length: Math.max(saved.length, 9) }, (_, i) => i);
  const max = Math.max(1, ...saved.map((r) => r.ms), ...live.map((r) => r.ms));
  const current = run.running ? (live.length ? Math.min(total - 1, Math.max(...live.map((r) => r.f)) + 1) : 0) : view ?? (live.length ? Math.max(...live.map((r) => r.f)) : 0);
  const at = (rows, f) => rows.find((r) => r.f === f);
  const base = at(live, 0) || at(saved, 0), best = live.length ? live.reduce((a, b) => (a.ms < b.ms ? a : b)) : null;
  return (
    <div className="exp">
      <div className="exp-intro">
        <h3>Freezing makes every training step cheaper</h3>
        <p>The paper's Fig. 5 on our GPU. <code>train.py --profile</code> trains ResNet-18 on CIFAR-10 with 0, 1, … 8 of its 10 units frozen and times each step. A frozen unit still runs forward but is skipped in the backward pass and the optimiser.</p>
      </div>
      <UnitStrip total={total} frozen={current} active={run.running} util={(latest.util ?? 0) / 100} />
      <div className="exp-row">
        <div className="exp-ctl">
          <RunBar run={run} busy={busy} label="MEASURE ALL LEVELS" eta="≈ 2 min on the RTX 4050" onStart={() => { setLive([]); setView(null); run.start(); }} />
          {!run.running && <Field label="show freezing level"><Seg options={levels.map((l) => [l, l])} value={current} onChange={setView} /></Field>}
          <div className="reads">
            <Read k="step time · 0 frozen" v={base ? `${fmt(base.ms, 1)} ms` : "–"} />
            <Read k={`step time · ${current} frozen`} v={(at(live, current) || at(saved, current)) ? `${fmt((at(live, current) || at(saved, current)).ms, 1)} ms` : "–"} accent />
            <Read k="speed-up so far" v={base && (best || saved.length) ? `${fmt(base.ms / (best || saved[saved.length - 1]).ms, 2)}×` : "–"} />
          </div>
          <Console run={run} height={130} />
        </div>
        <div className="exp-viz">
          <div className="bars">
            {levels.map((f) => {
              const s = at(saved, f), l = at(live, f);
              return (
                <div key={f} className={`bcol ${f === current ? "cur" : ""}`} onClick={() => !run.running && setView(f)}>
                  <div className="bstack">
                    {s && <div className="ghost" style={{ height: `${(s.ms / max) * 100}%` }} />}
                    {l && <div className="fill" style={{ height: `${(l.ms / max) * 100}%` }}><em>{fmt(l.ms, 0)}</em></div>}
                  </div>
                  <span className="mono">{f}</span>
                  <span className="mono w">{l ? `${fmt(l.w, 0)} W` : s ? `${fmt(s.w, 0)} W` : ""}</span>
                </div>
              );
            })}
          </div>
          <div className="legend mono"><span><i className="g" />saved profile</span><span><i className="l" />measured now</span><span>ms per step · units frozen · GPU watts</span></div>
          <p className="note">Power stays almost flat while each step gets shorter, so the energy per step falls with it.</p>
        </div>
      </div>
    </div>
  );
}

/* ================================================================ 2 · the layer tuner, live */
export function TunerExp({ data, busy, onDone }) {
  const [mode, setMode] = useState("tuner");
  const [epochs, setEpochs] = useState(8);
  const [after, setAfter] = useState(4);
  const [eps, setEps] = useState([]);
  const run = useRun("tuner", {
    onLine: (line) => {
      const m = line.match(EPOCH_RE);
      if (m) setEps((e) => [...e, { e: +m[1], f: +m[2], psi: +m[3], prog: +m[4], sec: +m[5], min: +m[6], w: +m[7], kj: +m[8], acc: +m[9] }]);
    },
    onDone,
  });
  const last = eps[eps.length - 1];
  const ref = useMemo(() => {
    const r = (data.runs || {}).vanilla;
    return r ? r.map((x) => ({ e: num(x.epoch), acc: num(x.test_acc) })).filter((x) => Number.isFinite(x.e)) : [];
  }, [data]);
  const W = 600, H = 220, E = Math.max(epochs, last?.e || 0);
  const X = (e) => ((e - 0.5) / E) * W, Y = (a) => H - ((a - 0.3) / 0.7) * H;
  const refPts = ref.filter((r) => r.e <= E);
  const secMax = Math.max(1, ...eps.map((x) => x.sec));
  return (
    <div className="exp">
      <div className="exp-intro">
        <h3>The layer tuner decides, epoch by epoch, how much to freeze</h3>
        <p>Every epoch the tuner measures how much each unit is still learning (gradient variance), turns it into the frozen penalty ψ (Eq. 3), and freezes the prefix that maximises ψ × speed (Eq. 15). Watch the units ice over and the epoch time fall.</p>
      </div>
      <UnitStrip frozen={last?.f || 0} active={run.running} />
      <div className="exp-row">
        <div className="exp-ctl">
          <Field label="mode"><Seg disabled={run.running} options={[["tuner", "IceFrog tuner"], ["vanilla", "no freezing"]]} value={mode} onChange={setMode} /></Field>
          <Field label="epochs"><Seg disabled={run.running} options={[[4, 4], [8, 8], [12, 12], [20, 20]]} value={epochs} onChange={setEpochs} /></Field>
          {mode === "tuner" && <Field label="freezing allowed after epoch"><Seg disabled={run.running} options={[[2, 2], [4, 4], [8, 8]]} value={after} onChange={setAfter} /></Field>}
          <RunBar run={run} busy={busy} label="TRAIN" eta={`≈ ${Math.round(epochs * 0.4)} min`} onStart={() => { setEps([]); run.start({ mode, epochs, freeze_after: mode === "tuner" ? after : 0 }); }} />
          <div className="reads">
            <Read k="epoch" v={last ? `${last.e} / ${epochs}` : "–"} />
            <Read k="units frozen" v={last ? last.f : "–"} accent />
            <Read k="ψ kept" v={last ? fmt(last.psi, 3) : "–"} />
            <Read k="test accuracy" v={last ? `${fmt(last.acc * 100, 1)} %` : "–"} accent />
            <Read k="training time" v={last ? `${fmt(last.min, 1)} min` : "–"} />
            <Read k="energy (train.py)" v={last ? `${fmt(last.kj, 1)} kJ` : "–"} />
          </div>
        </div>
        <div className="exp-viz">
          <svg viewBox={`0 0 ${W} ${H + 24}`} className="plot">
            {[0.4, 0.6, 0.8, 0.9].map((a) => <g key={a}><line x1="0" x2={W} y1={Y(a)} y2={Y(a)} stroke="#ffffff12" /><text x="4" y={Y(a) - 4} className="ax">{a * 100}%</text></g>)}
            {refPts.length > 1 && <path d={refPts.map((p, i) => `${i ? "L" : "M"}${X(p.e)} ${Y(p.acc)}`).join("")} stroke="#c7cdd0" strokeDasharray="6 6" fill="none" strokeWidth="2" />}
            {eps.length > 0 && <path className="drawn" d={eps.map((p, i) => `${i ? "L" : "M"}${X(p.e)} ${Y(p.acc)}`).join("")} stroke="#c8f031" fill="none" strokeWidth="3" />}
            {eps.map((p) => <circle key={p.e} cx={X(p.e)} cy={Y(p.acc)} r="4.5" fill="#c8f031" />)}
            {Array.from({ length: E }, (_, i) => <text key={i} x={X(i + 1)} y={H + 18} textAnchor="middle" className="ax">{i + 1}</text>)}
          </svg>
          <div className="legend mono"><span><i className="l" />accuracy now</span>{refPts.length > 1 && <span><i className="g dash" />saved run without freezing</span>}<span>by epoch</span></div>
          <div className="epbars">
            {eps.map((p) => (
              <div key={p.e} className="ep" title={`epoch ${p.e}`}>
                <div style={{ height: `${(p.sec / secMax) * 100}%`, background: p.f ? `linear-gradient(#c7cdd0, #9fd8c8)` : "#c8f031" }} />
                <span className="mono">{fmt(p.sec, 0)}s</span>
              </div>
            ))}
            {!eps.length && <span className="note">Seconds per epoch appear here; icy bars are epochs with frozen units.</span>}
          </div>
          <Console run={run} height={96} />
        </div>
      </div>
    </div>
  );
}
