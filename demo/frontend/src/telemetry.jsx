import { createContext, useContext, useEffect, useRef, useState } from "react";

/** Live hardware readings from the backend (NVML for the GPU, psutil for CPU, RAM and battery),
 *  polled twice a second and shared by every page. */
const Ctx = createContext({ static: {}, samples: [], latest: {}, connected: false });
const KEEP = 4 * 150;   // 150 s at 4 samples per second

export function TelemetryProvider({ children }) {
  const [state, setState] = useState({ static: {}, samples: [], latest: {}, connected: false });
  const seq = useRef(0);
  useEffect(() => {
    let stop = false, timer;
    const tick = async () => {
      try {
        const r = await (await fetch(`/api/telemetry?since=${seq.current}`)).json();
        if (r.seq < seq.current) seq.current = 0;          // backend restarted
        else seq.current = r.seq;
        if (!stop) setState((s) => {
          const samples = r.samples.length ? [...s.samples, ...r.samples].slice(-KEEP) : s.samples;
          return { static: r.static, samples, latest: samples[samples.length - 1] || {}, connected: true };
        });
      } catch (e) {
        if (!stop) setState((s) => ({ ...s, connected: false }));
      }
      if (!stop) timer = setTimeout(tick, 500);
    };
    tick();
    return () => { stop = true; clearTimeout(timer); };
  }, []);
  return <Ctx.Provider value={state}>{children}</Ctx.Provider>;
}

export const useTelemetry = () => useContext(Ctx);

export const isReal = (st) => st?.source === "nvml";

/** Colour for a 0..1 heat value: ice → lime → amber → orange. */
export function heat(x) {
  const stops = [[0, [199, 205, 208]], [0.45, [200, 240, 49]], [0.75, [242, 194, 78]], [1, [255, 145, 87]]];
  const v = Math.max(0, Math.min(1, Number.isFinite(x) ? x : 0));
  for (let i = 1; i < stops.length; i++) {
    if (v <= stops[i][0]) {
      const [a, ca] = stops[i - 1], [b, cb] = stops[i], t = (v - a) / (b - a);
      return `rgb(${ca.map((c, k) => Math.round(c + (cb[k] - c) * t)).join(",")})`;
    }
  }
  return "rgb(255,145,87)";
}
