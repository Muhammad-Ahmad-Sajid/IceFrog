# IceFrog live demo · Group 5

Three pages, served by one backend:

* **Start page** (`http://localhost:8000`): a glass crystal refracting the project name, drawn live with WebGL.
  It spins faster as the GPU gets busier. Live chips show GPU watts, load, temperature and battery.
* **Lab** (`#lab`): the laptop's hardware, read live (GPU through NVIDIA NVML, CPU/RAM/battery through psutil),
  a 2-minute oscilloscope of power, load and temperature, and every experiment as a button that starts the real run:
  01 freezing speed (`train.py --profile`), 02 layer tuner (`train.py --mode tuner`), 03 two jobs sharing the GPU
  (`train.py --bench` ×2) and the predictor refit (`fit_slowdown.py`), 04 the authors' 48-GPU simulator with
  IceFrog/Lucid/Optimus/Pollux, EcoFrog λE and the measured sharing slowdown. Each finished run is logged with the
  GPU energy measured while it ran.
* **Slides** (`#deck/1`): the presentation, unchanged.

* **Backend:** FastAPI (`backend\main.py`, logic and telemetry in `backend\core.py`)
* **Frontend:** React + Vite (`frontend\src`): `hero\` start page, `lab\` live lab, `slides\` deck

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
   This installs FastAPI, psutil and nvidia-ml-py into the project venv, downloads the frontend packages (about 60 MB) and builds the frontend.

## Every time

```
cd %USERPROFILE%\Documents\icefrog\demo
start.bat
```

The browser opens at http://localhost:8000. Keep the black window open: it is the backend. Press Ctrl+C there to stop.

## Controls in the slides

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
* **Lab says DEMO DATA**: the backend was started with `ICEFROG_FAKE_TELEMETRY=1`. Close it and run `start.bat` normally.
* **Lab says NO GPU**: NVML could not be read. Check that `nvidia-smi` works in the same Command Prompt.
* **Plug the charger in** before the demo: on battery the laptop limits the GPU, and the lab shows a warning.
