<div align="center">

# ❄️ IceFrog on One Laptop GPU

**Reproducing a layer-freezing GPU-cluster scheduler on a single RTX 4050, plus two extensions of our own**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.6-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![NVIDIA](https://img.shields.io/badge/GPU-RTX%204050%20Laptop-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React%2019-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Paper](https://img.shields.io/badge/Paper-IEEE%20TPDS%202025-00629B)](https://zenodo.org/records/14830066)

[Overview](#-overview) •
[Results](#-results) •
[Structure](#-repository-structure) •
[Setup](#%EF%B8%8F-setup) •
[Experiments](#-running-the-experiments) •
[Live demo](#-live-demo) •
[Team](#-team)

</div>

---

## 📖 Overview

**IceFrog** (Gao *et al.*, *IEEE Transactions on Parallel and Distributed Systems*, 2025) schedules deep-learning training jobs on GPU clusters. It builds on one observation:

> The early layers of a neural network stop learning long before the later ones.

**Freezing** those layers skips their backward pass and weight updates, so every training step gets cheaper. IceFrog uses the saved time to run jobs faster and to let lightly loaded jobs **share** a GPU.

We reproduced it with what a student team has: **one laptop GPU**.

| | What we did |
| :-- | :-- |
| 🧊 **Layer freezing** | Implemented freezing, the frozen penalty **ψ** (Eq. 3) and the **layer tuner** (Eq. 15) in PyTorch, and measured them on a real GPU |
| 🖥️ **Cluster** | Reproduced the 48-GPU results with the **authors' released simulator** |
| ⚡ **Novelty 1: EcoFrog** | Added an energy weight **λE** to IceFrog's scheduling objective |
| 🔀 **Novelty 2: Sharing slowdown** | Replaced the paper's fixed 0.9 with a predictor **learned from real job pairs** |
| 📊 **Live demo** | Built a React + FastAPI app that shows the GPU's **real power, load and temperature** while every experiment runs |

```mermaid
flowchart LR
    A[train.py] --> R[(results/)]
    P[pair.py] --> PC[pairs2.csv] --> F[fit_slowdown.py]
    F -- slowdown model --> S[authors' simulator]
    E[patch scripts] --> S --> J[(summary.json)]
    R --> D[Live demo]
    J --> D
```

---

## 📈 Results

### 🧊 Single GPU: ResNet-18 on CIFAR-10

| Experiment | Result |
| :-- | :-- |
| Step time, 0 vs 8 of 10 units frozen | 84.4 ms → 30.8 ms · **2.7× faster** · power flat at 63–70 W |
| Time to 93%, no freezing (seeds 0 / 1) | 9.2 / 9.4 min · 38.2 / 34.6 kJ |
| Time to 93%, layer tuner from epoch 20 | 8.7 / 8.4 min · **≈ 1.09× faster** · 36.0 / 34.0 kJ |
| Tuner allowed to freeze early | ❌ never reaches 93% |
| Fixed schedule without / with ψ-compensated progress | 93.05% / **93.57%** final accuracy |

> [!NOTE]
> The paper reports 1.2–2.1× on larger models and longer runs. On short CIFAR-10 training, the frozen phase is brief, so the gain is smaller.

### 🖥️ Cluster: authors' simulator, 12 nodes × 4 GPUs, load 1×

| Scheduler | Avg. job completion time | IceFrog speed-up (ours) | Paper |
| :-- | :--: | :--: | :--: |
| **IceFrog** | **0.345 h** | – | – |
| Pollux | 0.403 h | 1.17× | 1.51× |
| Optimus | 0.523 h | 1.52× | 1.84× |
| Lucid | 0.638 h | 1.85× | 1.94× |

✅ Same ranking as the paper, with smaller margins against Optimus and Pollux.

### ⚡ Novelty 1: EcoFrog, change vs IceFrog at load 1×

| λE | Avg. job time | Cluster energy |
| :--: | :--: | :--: |
| 0.1 | −1.9% | −2.9% |
| **0.3** | **−1.1%** | **−3.7%** |
| 1 | +17.7% | −5.2% |
| 3 | +19.3% | −5.6% |

> [!TIP]
> A small λE (0.1–0.3) saves energy **and** finishes jobs slightly sooner. At load 2× the cluster has no spare capacity, so the saving is at most 1.6%.

### 🔀 Novelty 2: measured GPU-sharing slowdown

Across **21 valid job pairs**, a shared job keeps **0.40–0.80** of its speed, never the assumed 0.9. All errors are on pairs the model never saw (grouped 5-fold cross-validation).

| Predictor | Mean absolute error |
| :-- | :--: |
| Paper's constant 0.9 | 0.381 |
| Best single constant | 0.104 |
| Linear regression | 0.034 |
| Random forest | **0.026** (15× lower) |

> [!IMPORTANT]
> Inside the simulator, the better prediction changes average job time by at most ±1.6%: IceFrog's sharing decisions already hold up. Turning sharing off makes jobs **6.7% slower** at load 4×.

---

## 📁 Repository structure

```text
icefrog/
├── train.py               # freezing, ψ, layer tuner, profile/bench modes, GPU energy meter
├── pair.py                # runs jobs alone and in pairs → results/pairs2.csv
├── fit_slowdown.py        # fits and cross-validates sharing-slowdown predictors
├── compare.py             # time and energy to 92 / 93 / 94% accuracy
├── results/               # Raw CSV results (profiles, training runs, pairs2.csv, slowdown_eval.csv, cluster_summary.csv) and plots
├── simulator-artifact/    # authors' simulator (download separately)
│   ├── fix_numpy.py           # NumPy 2 compatibility
│   ├── novelty2_patch.py      # --truth, --belief, --fix_partner
│   ├── novelty2_patch2.py     # --share_rule
│   ├── ecofrog_patch.py       # --lambda_e, --p_idle, --p_max, energy accounting
│   └── summarize.py           # result table against a reference run
└── demo/                  # live web demo
    ├── backend/           # FastAPI: NVML telemetry, runs experiments, reads results
    ├── frontend/          # React + Vite: start page, live lab, slides
    ├── setup.bat
    └── start.bat
```

---

## ⚙️ Setup

**Requirements:** Windows 10/11 · NVIDIA GPU with a current driver · Python 3.12 · Node.js LTS (demo only)

```bat
cd icefrog
python -m venv venv
venv\Scripts\activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install nvidia-ml-py pandas scikit-learn matplotlib
```

CIFAR-10 downloads into `data/` on the first run.

---

## 🧪 Running the experiments

<details>
<summary><b>🧊 Layer freezing on one GPU</b></summary>

```bat
:: Step time at every freezing level (paper Fig. 5). The tuner needs this file.
python train.py --profile

:: No freezing, and the layer tuner
python train.py --out results/vanilla.csv
python train.py --mode tuner --freeze-after 20 --out results/tuner_after20.csv

:: Second seed
python train.py --seed 1 --out results/vanilla_s1.csv
python train.py --mode tuner --freeze-after 20 --seed 1 --out results/tuner_after20_s1.csv

:: Fixed schedule, without and with ψ-compensated progress
python train.py --mode fixed --freeze 5 --freeze-at 20 --out results/fixed50.csv
python train.py --mode fixed --freeze 5 --freeze-at 20 --compensate --out results/fixed50_psi.csv

:: Time and energy to accuracy for every run
python compare.py
```

</details>

<details>
<summary><b>🔀 GPU sharing measurement</b></summary>

```bat
python pair.py
python fit_slowdown.py
```

</details>

<details>
<summary><b>🖥️ Cluster simulator, EcoFrog and Novelty 2</b></summary>

1. Download the IceFrog artifact from [Zenodo record 14830066](https://zenodo.org/records/14830066) and extract it to `simulator-artifact/`.
2. Copy our patch scripts and `summarize.py` into that folder, then run:

```bat
cd simulator-artifact
python -m pip install mip easydict pyyaml autograd pymoo
python fix_numpy.py
python novelty2_patch.py
python novelty2_patch2.py
python ecofrog_patch.py
```

All patches are **off by default**, so the simulator still reproduces the original results.

```bat
:: IceFrog and Lucid at load 1x
python simulator.py --policy=simple_icefrog --workload=workloads-1.0/ --yaml=config/macro/fairness-1.yaml --output=out_icefrog --min-nodes=12 --num-gpus=4 --batch_fixed=True --GPUSharing=True --interval=300
python simulator.py --policy=lucid --workload=workloads-1.0/ --yaml=config/macro/fairness-1.yaml --output=out_lucid --min-nodes=12 --num-gpus=4 --GPUSharing=True --interval=30

:: EcoFrog with lambda_e = 0.3
python simulator.py --policy=simple_icefrog --workload=workloads-1.0/ --yaml=config/macro/fairness-1.yaml --output=eco_l0.3 --min-nodes=12 --num-gpus=4 --batch_fixed=True --GPUSharing=True --interval=300 --lambda_e=0.3

:: Novelty 2: measured slowdown as truth, our model as IceFrog's belief
python simulator.py --policy=simple_icefrog --workload=workloads-1.0/ --yaml=config/macro/fairness-1.yaml --output=out_n2_learned --min-nodes=12 --num-gpus=4 --batch_fixed=True --GPUSharing=True --interval=300 --truth=measured --fix_partner=True --belief=learned

:: Result tables
python summarize.py out_ icefrog
python summarize.py eco_ l0
```

Optimus and Pollux use `--freeze=None --GPUSharing=False --interval=120`.

</details>

---

## 📊 Live demo

```bat
cd demo
setup.bat
cd ..
start.bat
```

> [!TIP]
> `setup.bat` is needed only once. It leaves the window in `demo\frontend`, so run `cd ..` before `start.bat`.

The browser opens at **http://localhost:8000**:

| Page | What it shows |
| :-- | :-- |
| ❄️ **Start page** | A WebGL ice crystal whose spin follows GPU load, live hardware readings and headline results |
| 🔬 **Lab** | Live GPU power, load, temperature, clocks, memory and battery, plus four experiments that run the real scripts: freezing speed, layer tuner, GPU sharing, and the 48-GPU cluster with EcoFrog and Novelty 2. Every run is logged with its measured GPU energy |
| 🎞️ **Slides** | The presentation, with speaker notes (press **N**) |

> [!WARNING]
> Keep the laptop plugged in. On battery the GPU is power-limited and the measurements change.

---

## 🔍 Differences between the paper and the released code

- The ILP objective in the code differs from the paper's **Eq. 18**.
- ψ is **1 − F/A** in the code and **A/(F + A)** in the paper. `train.py` supports both with `--psi-form`.
- Sharing uses a fixed rule (each job ≤ 55% busy), and the simulated slowdown is **(120 − combined utilisation) / 20**, not 0.9.
- The sharing-partner lookup compares a job's allocation with itself. `--fix_partner` corrects it.
- The code needs small fixes for NumPy 2, and the FreezeOut baselines need a profile file that is not included.

---

## ⚠️ Limitations

- One consumer laptop GPU, one small dataset, two seeds for time to accuracy.
- Cluster results come from a simulator with a linear GPU power model.
- The sharing model is fitted on two networks and one GPU type.

---

## 👥 Team

<div align="center">

**Group 5** — Faculty of Computer Science and Engineering, GIKI, Topi, Swabi

Mohsin Saeed (2024307) · Zawar Fahim (2024494) · Hamza Sami (2024212) · Asad Akmal (2024355) · Ahmad Sajid (2024338)

</div>

---

## 🙏 Acknowledgements

We thank the IceFrog authors for releasing their simulator and job traces. The simulator code in `simulator-artifact/` belongs to its authors.
