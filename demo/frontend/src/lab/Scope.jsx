import { useTelemetry } from "../telemetry.jsx";
import { fmt } from "../api.js";

const KIND = { profile: "freezing profile", tuner: "layer tuner", pair: "GPU sharing", solo: "solo job", fit: "fit predictor", sim: "cluster sim" };

/** Last 120 s of real GPU power, utilisation and temperature, with the runs marked on it. */
export default function Scope({ span = 120 }) {
  const { samples, static: S } = useTelemetry();
  const W = 1000, H = 190, now = samples.length ? samples[samples.length - 1].t : 0;
  const pts = samples.filter((s) => s.t >= now - span);
  const X = (t) => W - ((now - t) / span) * W;
  const pmax = Math.max(S.power_limit_w || 80, ...pts.map((s) => s.power_w || 0)) * 1.05;
  const path = (key, max, min = 0) => {
    let d = "", pen = false;
    pts.forEach((s) => {
      const v = s[key];
      if (v == null) { pen = false; return; }
      const y = H - ((v - min) / (max - min)) * H;
      d += `${pen ? "L" : "M"}${X(s.t).toFixed(1)} ${y.toFixed(1)}`;
      pen = true;
    });
    return d;
  };
  // run bands
  const bands = [];
  pts.forEach((s) => {
    const last = bands[bands.length - 1];
    if (s.run_id) {
      if (last && last.id === s.run_id && s.t - last.t1 < 2) last.t1 = s.t;
      else bands.push({ id: s.run_id, kind: s.run_kind, t0: s.t, t1: s.t });
    }
  });
  const cur = pts[pts.length - 1] || {};
  const powerArea = path("power_w", pmax);
  return (
    <div className="scope">
      <div className="scope-head">
        <span className="kv">GPU · last {span} s</span>
        <span className="lg"><i style={{ background: "#c8f031" }} />power {cur.power_w != null ? `${fmt(cur.power_w, 1)} W` : "–"}</span>
        <span className="lg"><i style={{ background: "#9fd8c8" }} />load {cur.util != null ? `${Math.round(cur.util)} %` : "–"}</span>
        <span className="lg"><i style={{ background: "#ff9157" }} />temp {cur.temp_c != null ? `${Math.round(cur.temp_c)} °C` : "–"}</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="scope-svg">
        <defs>
          <linearGradient id="pfill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#c8f031" stopOpacity=".35" /><stop offset="1" stopColor="#c8f031" stopOpacity="0" />
          </linearGradient>
        </defs>
        {[0.25, 0.5, 0.75].map((f) => <line key={f} x1="0" x2={W} y1={H * f} y2={H * f} stroke="#ffffff10" />)}
        {Array.from({ length: Math.floor(span / 10) }).map((_, i) => <line key={i} x1={W - (i * 10 * W) / span} x2={W - (i * 10 * W) / span} y1="0" y2={H} stroke="#ffffff08" />)}
        {bands.map((b) => (
          <g key={b.id + "-" + b.t0}>
            <rect x={X(b.t0)} width={Math.max(2, X(b.t1) - X(b.t0))} y="0" height={H} fill="#c8f03114" />
            <line x1={X(b.t0)} x2={X(b.t0)} y1="0" y2={H} stroke="#c8f03188" strokeDasharray="4 4" />
          </g>
        ))}
        {powerArea && <path d={`${powerArea}L${X(pts[pts.length - 1].t)} ${H}L${X(pts.find((s) => s.power_w != null)?.t ?? now)} ${H}Z`} fill="url(#pfill)" />}
        <path d={path("util", 100)} stroke="#9fd8c8" strokeWidth="1.6" fill="none" vectorEffect="non-scaling-stroke" opacity=".85" />
        <path d={path("temp_c", 100, 20)} stroke="#ff9157" strokeWidth="1.6" fill="none" vectorEffect="non-scaling-stroke" opacity=".85" />
        <path d={powerArea} stroke="#c8f031" strokeWidth="2.4" fill="none" vectorEffect="non-scaling-stroke" />
      </svg>
      <div className="scope-axis mono">
        <span>−{span} s</span>
        <span className="runs">{bands.map((b) => <em key={b.id + "-" + b.t0}>run {b.id} · {KIND[b.kind] || b.kind}</em>)}</span>
        <span>now · scale {fmt(pmax, 0)} W</span>
      </div>
    </div>
  );
}
