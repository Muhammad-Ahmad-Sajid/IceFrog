# IceFrog live demo · Group 5

A presentation app in the style of our slide deck that shows **every result we measured** and starts
**real runs live on the laptop**: the GPU profile, the layer tuner, a GPU-sharing pair and the authors'
cluster simulator. All charts are drawn from the files in `results\` and `simulator-artifact\`; nothing is typed in by hand.

* **Backend:** FastAPI (`backend\main.py`, logic in `backend\core.py`)
* **Frontend:** React + Vite (`frontend\src`), charts with d3-scale/d3-shape, our own animations

## Where it goes

Put this `demo` folder inside the `icefrog` folder, next to `train.py`, `pair.py`, `results\` and `simulator-artifact\`:

```
icefrog\
  train.py  pair.py  fit_slowdown.py  results\  simulator-artifact\  venv\
  demo\
    setup.bat  start.bat  backend\  frontend\
```

## One-time setup

1. Install **Node.js LTS** from https://nodejs.org (Windows Installer, default options). Close and reopen Command Prompt.
2. In Command Prompt:
   ```
   cd %USERPROFILE%\Documents\icefrog\demo
   setup.bat
   ```
   This installs FastAPI into the project venv, downloads the frontend packages (about 60 MB) and builds the frontend.

## Every time

```
cd %USERPROFILE%\Documents\icefrog\demo
start.bat
```

The browser opens at http://localhost:8000. Keep the black window open: it is the backend. Press Ctrl+C there to stop.

## Controls

| Key | Action |
|---|---|
| → / Space, ← | next / previous slide |
| N | speaker notes for the current slide (who presents, what to say) |
| F | full screen |
| Home / End | first / last slide |

Live buttons: **Measure live** (slide 4, about 2 min), **Train live** (slide 7, about 3 min for 8 epochs),
**Run together** (slide 9, about 1 min), **Simulate** (slide 12, 1–5 min). Only one run at a time, because there is one GPU.
After a run finishes, the charts reload with the new files.

## If something goes wrong

* **"Cannot reach the backend"**: `start.bat` is not running, or it stopped with an error in its window.
* **A live run stops at once**: read the last lines in the slide's console box. Usually a missing file
  (for example `results\pairs2.csv` for the pair slide) or the venv not active.
* **Charts say "No … yet"**: that result file does not exist yet. The slide tells you which command creates it.
* **Changing the frontend while developing**: run `start.bat` in one window and, in a second one,
  `cd frontend` then `npm run dev`; open http://localhost:5173 (changes appear instantly).
