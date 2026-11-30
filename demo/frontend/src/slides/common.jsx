import { useEffect, useRef } from "react";

/** Status line + scrolling console for a live run. */
export function LiveConsole({ run, height = 150, label = "live output" }) {
  const box = useRef(null);
  useEffect(() => { if (box.current) box.current.scrollTop = box.current.scrollHeight; }, [run.lines.length]);
  const failed = run.done && run.rc !== 0 && run.rc !== null;
  return (
    <div className="col" style={{ gap: 8 }}>
      <div className="row kv" style={{ justifyContent: "space-between", opacity: 1 }}>
        <span>
          <span className={`dot ${run.running ? "live" : failed || run.error ? "err" : ""}`} />
          {run.error ? run.error : run.running ? `running · ${Math.round(run.elapsed)} s` : run.done ? (failed ? `stopped (exit code ${run.rc})` : `finished · ${Math.round(run.elapsed)} s`) : "idle"}
        </span>
        <span style={{ opacity: 0.6 }}>{label}</span>
      </div>
      <div className="console" ref={box} style={{ height }}>
        {run.lines.length ? run.lines.join("\n") : "Press the button to start a real run on this laptop."}
      </div>
    </div>
  );
}

export function Pill({ onClick, disabled, a, b, stop }) {
  return (
    <button className={`pill ${stop ? "stop" : ""}`} onClick={onClick} disabled={disabled}>
      <span className="a"><span className="mono" style={{ fontWeight: 700, letterSpacing: "-.12em" }}>{stop ? "■" : "»"}</span><span>{a}</span></span>
      {b && <span className="b">{b}</span>}
    </button>
  );
}

export function RunButtons({ run, onStart, label, tag }) {
  return run.running
    ? <Pill stop onClick={run.stop} a="Stop" b={tag} />
    : <Pill onClick={onStart} a={label} b={tag} />;
}

export function Empty({ children }) {
  return <div className="empty">{children}</div>;
}

export function Tag({ children, kind = "" }) {
  return <span className={`tag ${kind}`}>{children}</span>;
}
