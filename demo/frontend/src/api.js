import { useCallback, useEffect, useRef, useState } from "react";

export async function fetchData() {
  const r = await fetch("/api/data");
  if (!r.ok) throw new Error(`backend answered ${r.status}`);
  return r.json();
}

/** Start a live run on the laptop and follow its output.
 *  kind: "profile" | "tuner" | "pair" | "sim". Only one run at a time (one GPU). */
export function useRun(kind, { onLine, onDone, show } = {}) {
  const [state, setState] = useState({ running: false, lines: [], done: false, rc: null, result: null, elapsed: 0, error: null, energy_j: 0 });
  const timer = useRef(null);
  const seen = useRef(0);
  const cb = useRef({ onLine, onDone, show });
  cb.current = { onLine, onDone, show };

  const poll = useCallback(async (id) => {
    try {
      const s = await (await fetch(`/api/status?since=${seen.current}`)).json();
      if (s.id !== id) return;
      seen.current = s.next ?? s.n;
      const visible = cb.current.show ? s.lines.filter(cb.current.show) : s.lines;
      if (s.lines.length) s.lines.forEach((l) => cb.current.onLine && cb.current.onLine(l));
      setState((st) => ({ ...st, lines: visible.length ? [...st.lines, ...visible].slice(-400) : st.lines, elapsed: s.elapsed, energy_j: s.energy_j }));
      if (s.done && seen.current >= s.n) {
        setState((st) => ({ ...st, running: false, done: true, rc: s.rc, result: s.result }));
        cb.current.onDone && cb.current.onDone(s);
        return;
      }
    } catch (e) {
      setState((st) => ({ ...st, error: "lost contact with the backend" }));
    }
    timer.current = setTimeout(() => poll(id), 700);
  }, []);

  const start = useCallback(async (params = {}) => {
    clearTimeout(timer.current);
    seen.current = 0;
    setState({ running: true, lines: [], done: false, rc: null, result: null, elapsed: 0, error: null, energy_j: 0 });
    try {
      const r = await fetch("/api/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind, params }) });
      const j = await r.json();
      if (!r.ok) throw new Error(j.detail || j.error || "could not start");
      poll(j.id);
    } catch (e) {
      setState((st) => ({ ...st, running: false, error: e.message }));
    }
  }, [kind, poll]);

  const stop = useCallback(async () => {
    await fetch("/api/stop", { method: "POST" });
  }, []);

  useEffect(() => () => clearTimeout(timer.current), []);
  return { ...state, start, stop };
}

/* ---------- helpers for result files ---------- */
export const num = (v) => (v === undefined || v === null || v === "" ? NaN : Number(v));

/** Time (minutes) and energy (kJ) when a training run first reached `target` accuracy. */
export function reach(rows, target) {
  const hit = (rows || []).find((r) => num(r.test_acc) >= target);
  if (!hit) return null;
  return { min: num(hit.train_time_s) / 60, kj: num(hit.energy_kj) };
}

export function parseKV(line) {
  const out = {};
  line.replace(/(\w+)=([^\s]+)/g, (_, k, v) => { out[k] = v; });
  return out;
}

export const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : "–");
export const pct = (v, d = 1) => (Number.isFinite(v) ? `${v > 0 ? "+" : ""}${(v * 100).toFixed(d)}%` : "–");

/** Our measured sharing model (fitted on 21 pairs on the RTX 4050 Laptop GPU). util in percent. */
export const predictedKept = (myUtil, otherUtil) =>
  Math.min(Math.max(0.997 - (0.043 * myUtil) / 100 - (0.528 * otherUtil) / 100, 0.1), 1);
