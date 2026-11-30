import { useCallback, useEffect, useState } from "react";
import Deck from "./Deck.jsx";
import Hero from "./hero/Hero.jsx";
import Lab from "./lab/Lab.jsx";
import { TelemetryProvider } from "./telemetry.jsx";
import { fetchData } from "./api.js";
import { Title, Scorecard, Built, Lessons, Thanks } from "./slides/Intro.jsx";
import { Profile, Variance, TimeToAccuracy, LiveTuner } from "./slides/Freezing.jsx";
import { SharingMeasured, LivePair, SharingScheduler } from "./slides/Sharing.jsx";
import { ClusterResults, LiveSim } from "./slides/Cluster.jsx";
import { EcoFrog } from "./slides/Eco.jsx";

/* Order, presenter, look and transition of every slide. `note` appears with the N key. */
const SLIDES = [
  { id: "title", Component: Title, who: "Mohsin Saeed", theme: "s-dark", tx: "sweep",
    note: "We are group 5. Everything you will see runs on one laptop GPU and is drawn from our own result files. The tags show how many runs were loaded." },
  { id: "score", Component: Scorecard, who: "Mohsin Saeed", theme: "s-light", tx: "torn",
    note: "Start with the honest summary: six things achieved, three partly, four not. We will show the evidence for each, live where we can." },
  { id: "built", Component: Built, who: "Mohsin Saeed", theme: "s-dark", tx: "sweep",
    note: "Our own trainer reproduces the single-GPU part of the paper. The authors' released simulator reproduces the cluster part. Our patches add both novelties, and are off by default." },
  { id: "profile", Component: Profile, who: "Zawar Fahim", theme: "s-dark", tx: "frost",
    note: "Paper Fig. 5 on our GPU. Optionally press Measure live: it re-measures every freezing level in about two minutes. Point out that power stays flat while step time falls." },
  { id: "variance", Component: Variance, who: "Zawar Fahim", theme: "s-deep", tx: "sweep",
    note: "Gradient variance per unit from our vanilla run. Move the epoch slider: ψ rises as the front units settle. ψ is the share of learning signal kept." },
  { id: "tta", Component: TimeToAccuracy, who: "Zawar Fahim", theme: "s-dark", tx: "sweep",
    note: "Key result for the single GPU. Freezing from mid-training is 1.09× faster to 93% over two seeds. Freezing early never reaches 93%. The paper reports 1.2–2.1×." },
  { id: "livetuner", Component: LiveTuner, who: "Zawar Fahim", theme: "s-novel", tx: "torn",
    note: "Live run: 8 epochs, freezing allowed from epoch 4, about 3 minutes. Talk over it: each epoch the tuner picks the frozen units with the highest ψ × speed." },
  { id: "sharing", Component: SharingMeasured, who: "Hamza Sami", theme: "s-dark", tx: "sweep",
    note: "Novelty 2. 30 pairs measured, 21 valid after the overlap check. Never 0.9. The partner's utilisation decides the slowdown. 15× lower error than 0.9." },
  { id: "livepair", Component: LivePair, who: "Hamza Sami", theme: "s-novel", tx: "sweep",
    note: "Pick a light pair (MobileNetV2 batch 32 and 64) to show sharing working, or two heavy jobs to show 0.45. About one minute." },
  { id: "n2sched", Component: SharingScheduler, who: "Hamza Sami", theme: "s-deep", tx: "sweep",
    note: "Honest result: the better prediction does not make jobs finish sooner. IceFrog's choice to share is right even with the real slowdown." },
  { id: "cluster", Component: ClusterResults, who: "Asad Akmal", theme: "s-dark", tx: "torn",
    note: "The authors' own simulator on our laptop, after fixing it for NumPy 2. IceFrog finishes first; speedups 1.85, 1.52, 1.17 against 1.94, 1.84, 1.51 in the paper." },
  { id: "livesim", Component: LiveSim, who: "Asad Akmal", theme: "s-novel", tx: "sweep",
    note: "Run IceFrog at load 1× on workload 1 and show it reproduces the saved workload-1 time exactly. Lucid is quicker (about 1 minute)." },
  { id: "eco", Component: EcoFrog, who: "Ahmad Sajid", theme: "s-novel", tx: "torn",
    note: "Novelty 1. λE 0.1–0.3 saves 3–4% energy at load 1× with no slower jobs. At 2× there is nothing spare to save. λE = 0 reproduces IceFrog exactly." },
  { id: "lessons", Component: Lessons, who: "Ahmad Sajid", theme: "s-dark", tx: "sweep",
    note: "What we found in the paper's code and in measuring on a laptop. These are the answers to 'how does your implementation compare with the paper'." },
  { id: "thanks", Component: Thanks, who: "Ahmad Sajid", theme: "s-dark", tx: "torn",
    note: "Summarise in one line, then questions." },
];

function useHash() {
  const [h, setH] = useState(location.hash);
  useEffect(() => {
    const on = () => setH(location.hash);
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return h;
}

/* #       → starting page (crystal + live GPU)
   #lab    → the live lab: hardware, every experiment
   #deck/N → the slides */
export default function App() {
  const hash = useHash();
  const page = hash.startsWith("#lab") ? "lab" : hash.startsWith("#deck") ? "deck" : "hero";
  useEffect(() => { document.body.dataset.page = page; }, [page]);
  return (
    <TelemetryProvider>
      {page === "hero" ? <Hero /> : page === "lab" ? <Lab /> : <Slides />}
    </TelemetryProvider>
  );
}

function Slides() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const load = useCallback(() => {
    fetchData().then((d) => { setData(d); setError(null); }).catch((e) => setError(e.message));
  }, []);
  useEffect(() => { load(); }, [load]);

  if (!data) {
    return (
      <div className="viewport" style={{ display: "grid", placeItems: "center", color: "var(--paper)" }}>
        <div className="col" style={{ alignItems: "center", gap: 16, maxWidth: 720, textAlign: "center" }}>
          <h1 className="hx" style={{ fontSize: 120 }}>ICE<span className="lime">FROG</span></h1>
          {error ? (
            <>
              <p className="lede" style={{ color: "var(--warn)" }}>Cannot reach the backend ({error}).</p>
              <p className="small mono">Start it in the demo\backend folder: python -m uvicorn main:app --port 8000</p>
              <button className="btn" onClick={load}>try again</button>
            </>
          ) : <p className="kv">loading results…</p>}
        </div>
      </div>
    );
  }
  return <Deck slides={SLIDES} data={data} reload={load} />;
}
