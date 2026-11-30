import { useEffect, useRef } from "react";
import { fmt } from "../api.js";

/** Small building blocks shared by the lab's experiments. */
export function Seg({ options, value, onChange, disabled }) {
  return (
    <div className="seg">
      {options.map(([v, label]) => (
        <button key={String(v)} className={v === value ? "on" : ""} disabled={disabled} onClick={() => onChange(v)}>{label}</button>
      ))}
    </div>
  );
}

export function Field({ label, children }) {
  return <label className="field"><span className="kv">{label}</span>{children}</label>;
}

/** Start/stop button with the run's state, time and measured GPU energy. */
export function RunBar({ run, onStart, label, eta, busy }) {
  const failed = run.done && run.rc !== 0 && run.rc !== null;
  return (
    <div className="runbar">
      {run.running
        ? <button className="go stop" onClick={run.stop}>■ STOP</button>
        : <button className="go" disabled={busy} onClick={onStart}>▶ {label}</button>}
      <span className="mono state">
        <span className={`dot ${run.running ? "live" : failed || run.error ? "err" : ""}`} />
        {run.error ? run.error
          : run.running ? `running · ${Math.round(run.elapsed)} s`
          : run.done ? (failed ? `stopped · exit ${run.rc}` : `finished · ${Math.round(run.elapsed)} s`)
          : busy ? "another run is using the GPU" : eta}
      </span>
      {(run.running || run.done) && <span className="mono nrg">GPU energy {fmt((run.energy_j || 0) / 1000, 2)} kJ</span>}
    </div>
  );
}

export function Console({ run, height = 140, empty = "Output of the real process appears here." }) {
  const box = useRef(null);
  useEffect(() => { if (box.current) box.current.scrollTop = box.current.scrollHeight; }, [run.lines.length]);
  return <pre className="lcon" ref={box} style={{ height }}>{run.lines.length ? run.lines.join("\n") : empty}</pre>;
}

export function Read({ k, v, accent, small }) {
  return <div className={`read ${small ? "sm" : ""}`}><span className="kv">{k}</span><b className={accent ? "lime" : ""}>{v}</b></div>;
}

/** The ten trainable units of ResNet-18: frozen ones turn to ice; the backward pulse stops at the ice. */
export function UnitStrip({ total = 10, frozen = 0, active = false, util = 1, labels }) {
  const names = labels || ["stem", "L1.0", "L1.1", "L2.0", "L2.1", "L3.0", "L3.1", "L4.0", "L4.1", "fc"].slice(0, total);
  const backFrom = (frozen / total) * 100;
  return (
    <div className={`strip ${active ? "on" : ""}`} style={{ "--n": total, "--back": `${backFrom}%`, "--speed": `${Math.max(0.5, 1.8 - util)}s` }}>
      <div className="units">
        {names.map((n, i) => (
          <div key={i} className={`unit ${i < frozen ? "ice" : ""}`} style={{ transitionDelay: `${i * 0.05}s` }}>
            <span>{n}</span>
            {i < frozen && <svg viewBox="0 0 20 20"><path d="M10 1v18M2 5.5l16 9M2 14.5l16-9" stroke="currentColor" strokeWidth="1.6" /></svg>}
          </div>
        ))}
      </div>
      <div className="pulse fwd" />
      <div className="pulse bwd" />
      <div className="strip-cap mono">
        <span>→ forward through all {total} units</span>
        <span>← backward only through {total - frozen} unfrozen</span>
      </div>
    </div>
  );
}
