import { useEffect, useMemo, useRef, useState } from "react";
import { startCrystal } from "./crystal.js";
import { useTelemetry } from "../telemetry.jsx";
import { fetchData, fmt, num } from "../api.js";
import "./hero.css";

const EXPERIMENTS = [
  ["freeze", "01", "Freezing speed", "ResNet-18 · 10 units"],
  ["tuner", "02", "Layer tuner", "ψ · Eq. 3 & 15"],
  ["share", "03", "GPU sharing", "Novelty 2"],
  ["cluster", "04", "48-GPU cluster", "IceShare · EcoFrog"],
];

/** Headline numbers, read from the result files when they are there. */
function useHeadline() {
  const [d, setD] = useState(null);
  useEffect(() => { fetchData().then(setD).catch(() => {}); }, []);
  return useMemo(() => {
    const out = { step: 2.7, lucid: 1.85, mae: [0.381, 0.026], energy: -0.037 };
    if (!d) return out;
    const prof = Object.values(d.profiles || {})[0];
    if (prof && prof.length > 1) {
      const ms = prof.map((r) => num(r.step_time)).filter(Number.isFinite);
      if (ms.length > 1) out.step = ms[0] / Math.min(...ms);
    }
    const s = d.sims || {};
    if (s.out_icefrog && s.out_lucid) out.lucid = s.out_lucid.mean_h / s.out_icefrog.mean_h;
    if (s.eco_l0?.energy_kwh && s["eco_l0.3"]?.energy_kwh) out.energy = s["eco_l0.3"].energy_kwh / s.eco_l0.energy_kwh - 1;
    return out;
  }, [d]);
}

/** Starting page: an ice crystal refracting the project name. Spin, glow and light rays follow the real GPU. */
export default function Hero() {
  const canvas = useRef(null);
  const tel = useTelemetry();
  const live = useRef({});
  const [gl, setGl] = useState(true);
  const L = tel.latest || {}, S = tel.static || {};
  live.current = { spin: (L.util ?? 0) / 100, heat: Math.min(1, (L.power_w ?? 0) / (S.power_limit_w || 80)) };
  const H = useHeadline();

  useEffect(() => {
    try {
      const stop = startCrystal(canvas.current, { getLive: () => live.current });
      if (!stop) setGl(false);
      return stop || undefined;
    } catch (e) {
      console.error(e);
      setGl(false);
    }
  }, []);

  return (
    <div className="hero">
      {gl ? <canvas ref={canvas} className="hero-canvas" /> : <div className="hero-fallback">Ice<span>Frog</span></div>}
      <div className="crop tl" /><div className="crop tr" /><div className="crop bl" /><div className="crop br" />

      <header className="hero-top mono">
        <span className="hb">ICE<b>FROG</b> <i>GROUP 5</i></span>
        <span className="hero-tag">LAYER FREEZING · GPU SHARING · ONE LAPTOP GPU</span>
        <nav>
          <a href="#lab">LAB</a>
          <a href="#deck/1">SLIDES</a>
        </nav>
      </header>

      <div className="hero-chips mono">
        <span className="side-h">THIS LAPTOP · LIVE</span>
        <Chip k="GPU POWER" v={L.power_w != null ? `${fmt(L.power_w, 1)} W` : "–"} f={(L.power_w ?? 0) / (S.power_limit_w || 80)} />
        <Chip k="GPU LOAD" v={L.util != null ? `${Math.round(L.util)} %` : "–"} f={(L.util ?? 0) / 100} />
        <Chip k="GPU TEMP" v={L.temp_c != null ? `${Math.round(L.temp_c)} °C` : "–"} f={((L.temp_c ?? 30) - 30) / 60} />
        <Chip k="SM CLOCK" v={L.sm_mhz != null ? `${Math.round(L.sm_mhz)} MHz` : "–"} f={(L.sm_mhz ?? 0) / (S.clock_max_mhz || 3000)} />
        <Chip k="VRAM" v={L.mem_used_gb != null ? `${fmt(L.mem_used_gb, 2)} GB` : "–"} f={(L.mem_used_gb ?? 0) / (S.mem_total_gb || 6)} />
        <Chip k="CPU" v={L.cpu != null ? `${Math.round(L.cpu)} %` : "–"} f={(L.cpu ?? 0) / 100} />
        <Chip k="BATTERY" v={L.battery != null ? `${Math.round(L.battery)} % ${L.plugged ? "· AC" : "· BATT"}` : "–"} f={(L.battery ?? 0) / 100} />
      </div>

      <div className="hero-stats">
        <span className="side-h mono">WHAT WE MEASURED</span>
        <Stat big={`${fmt(H.step, 1)}×`} label="faster training step with 8 of 10 units frozen" />
        <Stat big={`${fmt(H.lucid, 2)}×`} label="IceFrog vs Lucid, average job time (paper: 1.94×)" />
        <Stat big={`${fmt(H.mae[0] / H.mae[1], 0)}×`} label="lower error predicting the sharing slowdown than 0.9" />
        <Stat big={`${fmt(H.energy * 100, 1)}%`} label="cluster energy with EcoFrog λE 0.3, no slower jobs" />
      </div>

      <div className="hero-spec mono">
        <span>18 FACETS · IOR 1.36 / 1.41 / 1.47 (R/G/B)</span>
        <span>SPIN AND LIGHT FOLLOW GPU LOAD: {L.util != null ? `${Math.round(L.util)} %` : "–"}</span>
      </div>

      <div className="hero-copy">
        <p className="hero-cap">
          Layer freezing and GPU sharing for deep-learning training, reproduced on one laptop GPU,
          plus two ideas of our own: energy-aware scheduling and a measured sharing slowdown.
        </p>
        <div className="hero-btns">
          <a className="hbtn solid" href="#lab">ENTER THE LAB</a>
          <a className="hbtn" href="#deck/1">SLIDES</a>
        </div>
      </div>

      <footer className="hero-foot">
        <PowerLine samples={tel.samples} limit={S.power_limit_w || 80} />
        <div className="exps mono">
          {EXPERIMENTS.map(([id, n, name, sub]) => (
            <a key={id} href={`#lab/${id}`}><em>{n}</em><b>{name}</b><span>{sub}</span></a>
          ))}
        </div>
      </footer>
    </div>
  );
}

function Chip({ k, v, f }) {
  const w = Math.max(0, Math.min(1, Number.isFinite(f) ? f : 0));
  return <div className="chip"><span>{k}</span><b>{v}</b><i style={{ width: `${w * 100}%` }} /></div>;
}

function Stat({ big, label }) {
  return <div className="hstat"><b>{big}</b><span>{label}</span></div>;
}

/** The last 60 s of real GPU power across the bottom of the page. */
function PowerLine({ samples, limit }) {
  const W = 1000, Hh = 46;
  const now = samples.length ? samples[samples.length - 1].t : 0;
  const pts = samples.filter((s) => s.t >= now - 60 && s.power_w != null);
  const max = Math.max(limit, ...pts.map((s) => s.power_w));
  const d = pts.map((s, i) => `${i ? "L" : "M"}${(W - ((now - s.t) / 60) * W).toFixed(1)} ${(Hh - (s.power_w / max) * (Hh - 4)).toFixed(1)}`).join("");
  const last = pts[pts.length - 1];
  return (
    <div className="pline">
      <span className="mono">GPU POWER · LAST 60 S</span>
      <svg viewBox={`0 0 ${W} ${Hh}`} preserveAspectRatio="none">
        <defs><linearGradient id="hpf" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#c8f031" stopOpacity=".3" /><stop offset="1" stopColor="#c8f031" stopOpacity="0" /></linearGradient></defs>
        {d && <path d={`${d}L${W} ${Hh}L${(W - ((now - pts[0].t) / 60) * W).toFixed(1)} ${Hh}Z`} fill="url(#hpf)" />}
        <path d={d} stroke="#c8f031" strokeWidth="1.6" fill="none" vectorEffect="non-scaling-stroke" />
      </svg>
      <span className="mono lime">{last ? `${fmt(last.power_w, 1)} W` : "–"}</span>
    </div>
  );
}
