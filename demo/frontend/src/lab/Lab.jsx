import { useCallback, useEffect, useState } from "react";
import { fetchData, fmt } from "../api.js";
import { useTelemetry } from "../telemetry.jsx";
import Hardware from "./Hardware.jsx";
import Scope from "./Scope.jsx";
import { FreezeExp, TunerExp } from "./Freezing.jsx";
import { ShareExp } from "./Sharing.jsx";
import { ClusterExp } from "./Cluster.jsx";
import "./lab.css";

const TABS = [
  ["freeze", "01", "Freezing speed", "paper Fig. 5"],
  ["tuner", "02", "Layer tuner", "ψ · Eq. 3, 15"],
  ["share", "03", "GPU sharing", "Novelty 2"],
  ["cluster", "04", "48-GPU cluster", "IceShare · Novelty 1"],
];
const KIND = { profile: "freezing profile", tuner: "layer tuner", pair: "two jobs sharing", solo: "solo job", fit: "fit predictor", sim: "cluster simulation" };

export default function Lab() {
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);
  const [tab, setTab] = useState(() => (location.hash.match(/^#lab\/(\w+)/) || [])[1] || "freeze");
  const { latest, static: S, connected } = useTelemetry();
  const load = useCallback(() => fetchData().then((d) => { setData(d); setErr(null); }).catch((e) => setErr(e.message)), []);
  useEffect(() => { load(); }, [load]);
  useEffect(() => { try { history.replaceState(null, "", `#lab/${tab}`); } catch (e) { /* ignore */ } }, [tab]);
  const busy = !!latest.run_id;
  const props = { data: data || {}, busy, onDone: load };
  return (
    <div className="lab">
      <header className="lab-top">
        <a href="#" className="brand">ICE<span>FROG</span> <small>LAB</small></a>
        <nav className="mono">
          {TABS.map(([id, n, name]) => (
            <button key={id} className={tab === id ? "on" : ""} onClick={() => setTab(id)}><em>{n}</em>{name}</button>
          ))}
        </nav>
        <div className="top-r mono">
          <span className={`live-pill ${busy ? "on" : ""}`}><span className={`dot ${busy ? "live" : ""}`} />{busy ? `GPU BUSY · ${KIND[latest.run_kind] || latest.run_kind}` : "GPU IDLE"}</span>
          <a href="#deck/1">SLIDES →</a>
        </div>
      </header>
      {S.source === "demo" && <div className="demo-banner mono">DEMO DATA · the backend was started with ICEFROG_FAKE_TELEMETRY=1, so the hardware numbers are synthetic</div>}
      {!connected && <div className="demo-banner err mono">The backend is not answering. Start it with start.bat.</div>}
      <div className="lab-body">
        <Hardware />
        <main className="lab-main">
          <Scope />
          <div className="tabhead">
            {TABS.filter((t) => t[0] === tab).map(([id, n, name, ref]) => <div key={id}><em className="mono">{n}</em><h2>{name}</h2><span className="mono">{ref}</span></div>)}
          </div>
          {err && <div className="empty">Could not read your results: {err}</div>}
          {data && (
            <>
              <div hidden={tab !== "freeze"}><FreezeExp {...props} /></div>
              <div hidden={tab !== "tuner"}><TunerExp {...props} /></div>
              <div hidden={tab !== "share"}><ShareExp {...props} /></div>
              <div hidden={tab !== "cluster"}><ClusterExp {...props} /></div>
              <RunLog log={data.run_log || []} />
            </>
          )}
        </main>
      </div>
    </div>
  );
}

function RunLog({ log }) {
  if (!log.length) return <div className="runlog"><h4>Runs this session</h4><p className="note">Every run you start is listed here with the GPU energy measured while it ran.</p></div>;
  return (
    <div className="runlog">
      <h4>Runs this session · GPU energy measured on this laptop while each ran</h4>
      <table className="mono">
        <thead><tr><th>#</th><th>experiment</th><th>time</th><th>GPU energy</th><th>avg power</th><th>peak power</th><th>peak temp</th><th>exit</th></tr></thead>
        <tbody>
          {[...log].reverse().map((r) => (
            <tr key={r.id}>
              <td>{r.id}</td><td>{KIND[r.kind] || r.kind}</td><td>{fmt(r.seconds, 0)} s</td>
              <td className="lime">{fmt(r.energy_j / 1000, 2)} kJ</td><td>{r.avg_w != null ? `${fmt(r.avg_w, 1)} W` : "–"}</td>
              <td>{r.peak_w != null ? `${fmt(r.peak_w, 1)} W` : "–"}</td><td>{r.peak_temp != null ? `${Math.round(r.peak_temp)} °C` : "–"}</td>
              <td className={r.rc ? "warn" : ""}>{r.rc}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
