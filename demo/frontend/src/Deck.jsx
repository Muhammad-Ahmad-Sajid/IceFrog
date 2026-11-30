import { useCallback, useEffect, useState } from "react";

/** 1600x900 stage scaled to the window, slide transitions (sweep / torn / frost),
 *  keyboard navigation (arrows, space, Home/End), speaker notes (N) and fullscreen (F). */
export default function Deck({ slides, data, reload }) {
  const N = slides.length;
  const start = Math.min(N - 1, Math.max(0, (Number((location.hash.match(/^#deck\/(\d+)$/) || [])[1]) || 1) - 1));
  const [nav, setNav] = useState({ cur: start, prev: null, prevKey: 0, dir: 1, tx: "sweep", key: 0 });
  const [scale, setScale] = useState(1);
  const [notes, setNotes] = useState(false);

  useEffect(() => {
    const fit = () => setScale(Math.min(window.innerWidth / 1600, window.innerHeight / 900));
    fit();
    window.addEventListener("resize", fit);
    return () => window.removeEventListener("resize", fit);
  }, []);

  const go = useCallback((i) => {
    setNav((n) => {
      if (i < 0 || i >= N || i === n.cur) return n;
      const dir = i > n.cur ? 1 : -1;
      const tx = (dir > 0 ? slides[i].tx : slides[n.cur].tx) || "sweep";
      return { cur: i, prev: n.cur, prevKey: n.key, dir, tx, key: n.key + 1 };
    });
  }, [N, slides]);

  useEffect(() => {
    if (nav.prev === null) return;
    const t = setTimeout(() => setNav((n) => ({ ...n, prev: null })), 850);
    try { history.replaceState(null, "", `#deck/${nav.cur + 1}`); } catch (e) { /* ignore */ }
    return () => clearTimeout(t);
  }, [nav.key]);

  useEffect(() => {
    const onKey = (e) => {
      const tag = (e.target.tagName || "").toLowerCase();
      if (tag === "input" || tag === "select" || tag === "textarea") return;
      if (e.key === "ArrowRight" || e.key === "PageDown") { e.preventDefault(); go(nav.cur + 1); }
      else if (e.key === "ArrowLeft" || e.key === "PageUp") { e.preventDefault(); go(nav.cur - 1); }
      else if (e.key === " " && tag !== "button") { e.preventDefault(); go(nav.cur + 1); }
      else if (e.key === "Home") go(0);
      else if (e.key === "End") go(N - 1);
      else if (e.key === "n" || e.key === "N") setNotes((v) => !v);
      else if (e.key === "f" || e.key === "F") {
        if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen().catch(() => {});
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [go, nav.cur, N]);

  const s = slides[nav.cur];
  const f = nav.dir > 0 ? "f" : "b";
  const entering = nav.prev !== null;
  const pad = (n) => String(n).padStart(2, "0");

  const render = (i, extra, key) => {
    const sl = slides[i];
    const C = sl.Component;
    return (
      <section key={`${sl.id}-${key}`} className={`slide ${sl.theme} ${extra}`}>
        <C data={data} reload={reload} active={i === nav.cur} />
        <div className="foot"><span>IceFrog · Group 5 · {sl.who}</span></div>
      </section>
    );
  };

  return (
    <>
      <div className="prog"><i style={{ width: `${((nav.cur + 1) / N) * 100}%` }} /></div>
      <div className="viewport">
        <div className="stage" style={{ transform: `translate(-50%,-50%) scale(${scale})` }}>
          {entering && render(nav.prev, "on", nav.prevKey)}
          {render(nav.cur, `on ${entering ? `enter-${nav.tx}${nav.tx === "frost" ? "" : "-" + f}` : ""}`, nav.key)}
          {entering && nav.tx === "sweep" && <div key={"l" + nav.key} className={`fx-line ${f}`} />}
          {entering && nav.tx === "frost" && <div key={"fr" + nav.key} className={`frost ${f}`}><span>FROZEN</span></div>}
        </div>
      </div>
      {notes && (
        <div className="notes">
          <h5>Slide {nav.cur + 1} · {s.who} · ← → move · N hide · F fullscreen</h5>
          <p>{s.note}</p>
        </div>
      )}
      <div className="nav">
        <button className="wide" onClick={() => { location.hash = "#lab"; }}>LAB</button>
        <button aria-label="Previous slide" onClick={() => go(nav.cur - 1)}>‹</button>
        <button className="wide" onClick={() => setNotes((v) => !v)}>{pad(nav.cur + 1)} / {pad(N)} · NOTES</button>
        <button aria-label="Next slide" onClick={() => go(nav.cur + 1)}>›</button>
      </div>
    </>
  );
}
