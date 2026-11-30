import { useTelemetry, heat, isReal } from "../telemetry.jsx";
import { fmt } from "../api.js";

/** Left column of the lab: the laptop's hardware, read live. */
export default function Hardware() {
  const { latest: L = {}, static: S = {}, connected } = useTelemetry();
  const limit = S.power_limit_w || 80;
  const util = (L.util ?? 0) / 100;
  return (
    <aside className="hw">
      <div className="hw-head">
        <span className="kv">this laptop · live</span>
        <span className={`src ${isReal(S) ? "real" : "fake"}`}>{!connected ? "OFFLINE" : isReal(S) ? "NVML" : S.source === "demo" ? "DEMO DATA" : "NO GPU"}</span>
      </div>
      <div className="hw-name">{S.gpu_name || "–"}</div>
      {S.error && <div className="hw-err">{S.error}</div>}
      <GpuCard util={util} power={(L.power_w ?? 0) / limit} temp={L.temp_c} />
      <PowerGauge w={L.power_w} limit={limit} />
      <div className="hw-grid">
        <Stat k="GPU load" v={L.util} unit="%" frac={util} />
        <Stat k="memory bus" v={L.mem_util} unit="%" frac={(L.mem_util ?? 0) / 100} />
        <Stat k="temperature" v={L.temp_c} unit="°C" frac={((L.temp_c ?? 30) - 30) / 60} />
        <Stat k="SM clock" v={L.sm_mhz} unit="MHz" frac={(L.sm_mhz ?? 0) / (S.clock_max_mhz || 3000)} />
        <Stat k="VRAM" v={L.mem_used_gb} d={2} unit={`/ ${fmt(S.mem_total_gb, 0)} GB`} frac={(L.mem_used_gb ?? 0) / (S.mem_total_gb || 6)} />
        <Stat k="fan" v={L.fan} unit="%" frac={(L.fan ?? 0) / 100} />
        <Stat k="CPU" v={L.cpu} unit="%" frac={(L.cpu ?? 0) / 100} />
        <Stat k="RAM" v={L.ram_used_gb} d={1} unit={`/ ${fmt(L.ram_total_gb, 0)} GB`} frac={(L.ram_used_gb ?? 0) / (L.ram_total_gb || 16)} />
      </div>
      <Battery pct={L.battery} plugged={L.plugged} minutes={L.battery_min} />
      <div className="hw-energy">
        <div><span className="kv">GPU energy this session</span><b>{fmt((L.energy_j ?? 0) / 1000, 2)} kJ</b></div>
        <div><span className="kv">current run</span><b className="lime">{L.run_id ? `${fmt((L.run_energy_j ?? 0) / 1000, 2)} kJ` : "–"}</b></div>
      </div>
    </aside>
  );
}

function Stat({ k, v, unit, d = 0, frac }) {
  const f = Math.max(0, Math.min(1, Number.isFinite(frac) ? frac : 0));
  return (
    <div className="stat">
      <span className="kv">{k}</span>
      <b>{v == null ? "–" : fmt(v, d)} <small>{v == null ? "" : unit}</small></b>
      <i><em style={{ width: `${f * 100}%`, background: heat(f) }} /></i>
    </div>
  );
}

/** An RTX-style card drawn in SVG. Die glow = power, fans spin with utilisation, heat shimmer above it. */
function GpuCard({ util, power, temp }) {
  const glow = heat(power);
  const spin = util > 0.02 ? `${Math.max(0.25, 1.6 - util * 1.4)}s` : "0s";
  return (
    <svg className="gpu" viewBox="0 0 340 170" role="img" aria-label="GPU card">
      <defs>
        <radialGradient id="die" cx="50%" cy="50%" r="60%">
          <stop offset="0" stopColor={glow} stopOpacity={0.35 + power * 0.65} />
          <stop offset="1" stopColor={glow} stopOpacity="0" />
        </radialGradient>
        <linearGradient id="shroud" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#262b28" /><stop offset="1" stopColor="#151816" />
        </linearGradient>
      </defs>
      {[0, 1, 2].map((i) => (
        <path key={i} className="shimmer" style={{ animationDelay: `${i * 0.6}s`, opacity: Math.max(0, power - 0.25) }}
          d={`M${110 + i * 60} 26 q 8 -8 0 -14 q -8 -6 0 -12`} stroke={glow} strokeWidth="2" fill="none" />
      ))}
      <rect x="6" y="34" width="320" height="110" rx="14" fill="url(#shroud)" stroke="#3a413c" />
      <rect x="20" y="144" width="150" height="10" rx="2" fill="#c2a24a" opacity=".8" />
      {Array.from({ length: 24 }).map((_, i) => <rect key={i} x={24 + i * 6} y={146} width="3" height="8" fill="#8a7330" />)}
      <rect x="326" y="40" width="10" height="98" rx="2" fill="#4a514c" />
      {[90, 240].map((cx, k) => (
        <g key={cx} transform={`translate(${cx} 89)`}>
          <circle r="44" fill="#0c0e0d" stroke="#3a413c" strokeWidth="2" />
          <g className="fan" style={{ animationDuration: spin, animationPlayState: spin === "0s" ? "paused" : "running", animationDirection: k ? "reverse" : "normal" }}>
            {Array.from({ length: 9 }).map((_, i) => (
              <path key={i} transform={`rotate(${i * 40})`} d="M0 -6 C 14 -14, 26 -22, 36 -12 C 26 -10, 14 -4, 4 2 Z" fill="#2f3632" stroke="#4b544e" strokeWidth=".8" />
            ))}
          </g>
          <circle r="10" fill="#1d211f" stroke={glow} strokeWidth="2" />
        </g>
      ))}
      <rect x="140" y="60" width="50" height="58" rx="6" fill="url(#die)" />
      <rect x="150" y="70" width="30" height="38" rx="3" fill="#0d0f0e" stroke={glow} strokeWidth="1.5" />
      <text x="165" y="93" textAnchor="middle" fontSize="8" fill={glow} fontFamily="JetBrains Mono, monospace">{temp != null ? `${Math.round(temp)}°` : "GPU"}</text>
    </svg>
  );
}

/** Radial gauge: GPU board power against the power limit. */
function PowerGauge({ w, limit }) {
  const f = Math.max(0, Math.min(1, (w ?? 0) / limit));
  const R = 78, a0 = Math.PI * 0.8, a1 = Math.PI * 2.2;
  const pt = (a, r = R) => [110 + r * Math.cos(a), 100 + r * Math.sin(a)];
  const arc = (from, to) => {
    const [x0, y0] = pt(from), [x1, y1] = pt(to);
    return `M${x0} ${y0} A${R} ${R} 0 ${to - from > Math.PI ? 1 : 0} 1 ${x1} ${y1}`;
  };
  const a = a0 + (a1 - a0) * f;
  return (
    <div className="gauge">
      <svg viewBox="0 0 220 170">
        <path d={arc(a0, a1)} stroke="#2a302c" strokeWidth="14" fill="none" strokeLinecap="round" />
        {f > 0.005 && <path d={arc(a0, a)} stroke={heat(f)} strokeWidth="14" fill="none" strokeLinecap="round" style={{ transition: "d .4s" }} />}
        {Array.from({ length: 11 }).map((_, i) => {
          const t = a0 + ((a1 - a0) * i) / 10, [x0, y0] = pt(t, R - 16), [x1, y1] = pt(t, R - 22);
          return <line key={i} x1={x0} y1={y0} x2={x1} y2={y1} stroke="#6b746e" strokeWidth="2" />;
        })}
        <text x="110" y="104" textAnchor="middle" className="g-big" fill="#f1f1ee">{w != null ? fmt(w, 1) : "–"}</text>
        <text x="110" y="126" textAnchor="middle" className="g-small" fill="#a7aea9">WATTS · GPU BOARD</text>
        <text x="110" y="160" textAnchor="middle" className="g-small" fill="#6b746e">limit {fmt(limit, 0)} W</text>
      </svg>
    </div>
  );
}

function Battery({ pct, plugged, minutes }) {
  if (pct == null) return <div className="batt none"><span className="kv">battery</span><b>not reported</b></div>;
  const f = pct / 100, col = plugged ? "#c8f031" : f < 0.2 ? "#ff9157" : "#f2c24e";
  return (
    <div className={`batt ${plugged ? "" : "warn"}`}>
      <svg viewBox="0 0 120 50" width="120" height="50">
        <rect x="2" y="6" width="104" height="38" rx="7" fill="none" stroke="#6b746e" strokeWidth="3" />
        <rect x="108" y="17" width="8" height="16" rx="2" fill="#6b746e" />
        <rect x="8" y="12" width={92 * f} height="26" rx="4" fill={col} style={{ transition: "width .6s" }} />
        {plugged && <path d="M58 12 l-10 15 h9 l-4 11 l13 -17 h-9 l4 -9 z" fill="#111311" />}
      </svg>
      <div>
        <b>{Math.round(pct)} %</b>
        <span className="kv">{plugged ? "charger connected" : `on battery${minutes ? ` · ${Math.round(minutes)} min left` : ""}`}</span>
        {!plugged && <span className="warn-t">plug in: on battery the GPU is power-limited and the numbers change</span>}
      </div>
    </div>
  );
}
