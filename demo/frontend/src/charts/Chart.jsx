import { scaleLinear, scaleLog, scaleBand } from "d3-scale";
import { line as d3line, curveMonotoneX } from "d3-shape";

/** Small SVG chart kit with animated drawing (lines draw in, bars grow, dots pop).
 *  <Chart w h x={{domain, type, ticks, fmt, label}} y={{...}} >{({x, y}) => <>...</>}</Chart> */
export function Chart({ w, h, m = { t: 20, r: 24, b: 56, l: 64 }, x, y, children, className = "" }) {
  const iw = w - m.l - m.r, ih = h - m.t - m.b;
  const xs = makeScale(x, [0, iw]);
  const ys = makeScale(y, [ih, 0]);
  const xt = x.type === "band" ? x.domain : xs.ticks ? xs.ticks(x.ticks || 6) : [];
  let yt = ys.ticks ? ys.ticks(y.ticks || 5) : [];
  if (y.type === "log") yt = yt.filter((t) => Math.abs(Math.log10(t) - Math.round(Math.log10(t))) < 1e-6);
  return (
    <svg className={`chart ${className}`} width={w} height={h} viewBox={`0 0 ${w} ${h}`}>
      <g transform={`translate(${m.l},${m.t})`}>
        {yt.map((t) => <line key={"g" + t} className="grid" x1={0} x2={iw} y1={ys(t)} y2={ys(t)} />)}
        <g className="axis">
          <line x1={0} x2={iw} y1={ih} y2={ih} />
          {xt.map((t, i) => (
            <text key={"x" + i} x={x.type === "band" ? xs(t) + xs.bandwidth() / 2 : xs(t)} y={ih + 22} textAnchor="middle">
              {x.fmt ? x.fmt(t) : t}
            </text>
          ))}
          {yt.map((t, i) => <text key={"y" + i} x={-10} y={ys(t) + 4} textAnchor="end">{y.fmt ? y.fmt(t) : t}</text>)}
        </g>
        {x.label && <text x={iw / 2} y={ih + 46} textAnchor="middle" fill="currentColor" opacity={0.75} letterSpacing={1}>{x.label}</text>}
        {y.label && <text transform={`translate(${-m.l + 16},${ih / 2}) rotate(-90)`} textAnchor="middle" fill="currentColor" opacity={0.75} letterSpacing={1}>{y.label}</text>}
        {children({ x: xs, y: ys, iw, ih })}
      </g>
    </svg>
  );
}

function makeScale(s, range) {
  if (s.type === "band") return scaleBand().domain(s.domain).range(range).padding(s.padding ?? 0.25);
  const sc = (s.type === "log" ? scaleLog() : scaleLinear()).domain(s.domain).range(range);
  return s.nice === false ? sc : sc.nice();
}

/** Animated line. pts: [[x, y], ...] in data units. */
export function Line({ x, y, pts, color = "var(--lime)", width = 4, dash, delay = 0.2, dots = false, curve = true }) {
  const good = pts.filter((p) => Number.isFinite(p[0]) && Number.isFinite(p[1]));
  if (good.length < 1) return null;
  const gen = d3line().x((p) => x(p[0])).y((p) => y(p[1]));
  if (curve) gen.curve(curveMonotoneX);
  return (
    <g>
      {good.length > 1 && (
        <path d={gen(good)} fill="none" stroke={color} strokeWidth={width} strokeLinejoin="round" strokeLinecap="round"
          pathLength={dash ? undefined : 1} className={dash ? "fade" : "draw"} strokeDasharray={dash}
          style={{ "--d": `${delay}s` }} />
      )}
      {dots && good.map((p, i) => (
        <circle key={i} className="pop" cx={x(p[0])} cy={y(p[1])} r={5} fill={color}
          style={{ "--d": `${delay + 0.8 + i * 0.03}s` }} />
      ))}
    </g>
  );
}

export function HLine({ x, y, value, label, color = "var(--warn)", dash = "10 8" }) {
  const [x0, x1] = x.range();
  return (
    <g className="fade" style={{ "--d": "0.4s" }}>
      <line x1={x0} x2={x1} y1={y(value)} y2={y(value)} stroke={color} strokeWidth={3} strokeDasharray={dash} />
      {label && <text x={x1} y={y(value) - 10} textAnchor="end" fill={color} fontWeight={700}>{label}</text>}
    </g>
  );
}

/** Legend row rendered in HTML. items: [{label, color, dash}] */
export function Legend({ items }) {
  return (
    <div className="row" style={{ gap: 18, flexWrap: "wrap", font: "500 13px var(--f-mono)", letterSpacing: ".06em", textTransform: "uppercase", opacity: 0.9 }}>
      {items.map((it) => (
        <span key={it.label} style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
          <i style={{ display: "inline-block", width: 22, height: it.dash ? 0 : 12, borderRadius: 3, background: it.dash ? "none" : it.color,
            borderTop: it.dash ? `3px dashed ${it.color}` : "none" }} />
          {it.label}
        </span>
      ))}
    </div>
  );
}
