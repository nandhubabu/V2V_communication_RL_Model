# V2X Communication System
### Digital Twin + Reinforcement Learning for Intelligent V2X Connection Management

---

## Table of Contents
1. [What This Project Does](#what-this-project-does)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Setup & Installation](#setup--installation)
5. [How to Run](#how-to-run)
6. [Training Results](#training-results)
7. [Monitoring with TensorBoard](#monitoring-with-tensorboard)
8. [Exporting Charts & Data](#exporting-charts--data)
9. [How the RL Agent Works](#how-the-rl-agent-works)
10. [File Reference](#file-reference)

---

## What This Project Does

This system trains a **PPO Reinforcement Learning agent** to decide — for every vehicle on the road — whether to use:

- **V2I (Vehicle-to-Infrastructure):** Send data through a Base Station/RSU. Reliable (99% delivery) but slower (~20ms latency).
- **V2V (Vehicle-to-Vehicle):** Send data directly to a nearby vehicle. Ultra-fast (~2ms) but can fail when too many vehicles are nearby (channel interference).

The agent learns to **maximise packet delivery while minimising latency**, using a live SUMO traffic simulation as its environment.

---

## Architecture

```
            ┌───────────────┐
            │   Vehicles    │
            │───────────────│
            │ Sensors / GPS │
            │ Speed / Lane  │
            │ Acceleration  │
            └───────┬───────┘
                    │  Vehicle State (Position, Speed, Neighbours)
                    ▼
            ┌───────────────┐
            │ Base Station  │
            │ / RSU / Edge  │
            │───────────────│
            │  Digital Twin │ <─── Real-Time Feed of All Vehicles
            │ (Bird's Eye   │      via SUMO TraCI
            │    View)      │
            └───────┬───────┘
                    │
                    ▼
            ┌───────────────┐
            │  PPO RL Agent │
            │───────────────│
            │  Observation: │  [x, y, speed, neighbours] per vehicle
            │  Action:      │  V2I or V2V per vehicle (MultiDiscrete)
            │  Reward:      │  PDR - latency penalty - crash penalty
            └───────┬───────┘
                    │  Connection Instructions (V2V / V2I per vehicle)
                    ▼
            ┌───────────────┐
            │   Vehicles    │
            │  (optimised   │
            │  connection)  │
            └───────────────┘
```

---

## Project Structure

```
V2X-Communication/
│
├── agent/
│   ├── train.py             ← Main training script (run this to train)
│   ├── export_tb.py         ← Export TensorBoard charts to PNG + CSV
│   └── logs/
│       ├── tb_logs/         ← TensorBoard event files (auto-created)
│       ├── training_monitor/← Per-episode CSV logs (auto-created)
│       ├── eval_summary.csv ← RL policy evaluation results (50 episodes)
│       ├── baseline_summary.csv ← V2I-only baseline results
│       └── tb_export/       ← Exported charts and data
│           ├── charts/      ← PNG images of all metrics
│           ├── data/        ← CSV files of all metrics
│           └── summary/     ← final_values_summary.csv
│
├── env/
│   └── v2x_env.py           ← Gymnasium environment (wraps SUMO via TraCI)
│
├── src/
│   ├── simulation/
│   │   └── sumo_data/
│   │       ├── map.net.xml  ← Road network
│   │       ├── map.rou.xml  ← Vehicle routes
│   │       └── map.sumocfg  ← SUMO configuration file
│   └── visualization/
│       ├── plot_results.py  ← Plot evaluation results
│       └── sumo.py          ← SUMO utilities
│
├── requirement.txt          ← Python dependencies
└── README.md                ← You are here
```

---

## Setup & Installation

### 1. Install SUMO (Traffic Simulator)
Download and install SUMO for Windows from:
👉 https://sumo.dlr.de/docs/Downloads.php

Default install path: `C:\Program Files (x86)\Eclipse\Sumo`

> The code auto-detects SUMO from this path. If you installed elsewhere,
> set the environment variable: `$env:SUMO_HOME = "C:\your\sumo\path"`

### 2. Install Python Dependencies
```powershell
pip install -r requirement.txt
```

This installs:
| Package | Purpose |
|---|---|
| `stable-baselines3` | PPO reinforcement learning |
| `gymnasium` | RL environment interface |
| `matplotlib` / `seaborn` | Plotting |
| `pandas` / `numpy` | Data handling |
| `tensorboard` | Training dashboard |

---

## How to Run

### Quick Smoke Test (5,000 steps — ~10 minutes)
```powershell
python agent/train.py --timesteps 5000 --skip-baseline
```

### Full Training Run (500,000 steps — recommended)
```powershell
python agent/train.py --timesteps 500000
```

### Full Training with Custom Options
```powershell
# Save a checkpoint every 25,000 steps, run 100 evaluation episodes
python agent/train.py --timesteps 500000 --checkpoint-freq 25000 --eval-episodes 100
```

### All Command-Line Options
| Flag | Default | Description |
|---|---|---|
| `--timesteps` | `500000` | Total training steps |
| `--checkpoint-freq` | `50000` | Save model every N steps |
| `--eval-episodes` | `50` | Post-training evaluation episodes |
| `--skip-baseline` | off | Skip the V2I-only baseline comparison |

### What happens when you run it:
1. **Training** — PPO agent trains for N steps against the SUMO simulation
2. **Model saved** → `agent/models/final_model.zip`
3. **Evaluation** — Best model plays 50 episodes, results saved to `agent/logs/eval_summary.csv`
4. **Baseline** — V2I-only policy plays 50 episodes for comparison

---

## Training Results

Results from the last smoke-test run (3 runs × 5,000 steps each):

| Run | Reward | PDR | Latency (ms) | Explained Variance |
|---|---|---|---|---|
| v2x_ppo_1 | **778.7** | 1.0 (100%) | 7.5 ms | 0.635 |
| v2x_ppo_2 | 776.0 | 1.0 (100%) | 14.0 ms | 0.619 |
| v2x_ppo_3 | 777.5 | 1.0 (100%) | 9.4 ms | 0.627 |

**Key observations:**
- ✅ **PDR = 1.0 across all runs** — 100% packet delivery rate achieved
- ✅ **Reward trending upward** across all 3 runs (agent is learning)
- ✅ **Explained variance → 0.63** — value function is converging well
- ✅ **Latency as low as 5–7ms** — PPO is preferring V2V when safe

---

## Monitoring with TensorBoard

> ⚠️ Use `python -m tensorboard.main` — the `tensorboard` command is not on PATH by default on Windows.

```powershell
python -m tensorboard.main --logdir agent/logs/tb_logs --port 6006
```

Then open your browser: **http://localhost:6006**

### What you'll see:

| TensorBoard Section | Metric | What it means |
|---|---|---|
| `rollout/` | `ep_rew_mean` | Average reward per episode — should go **up** |
| `rollout/` | `ep_len_mean` | Episode length — fixed at 1000 steps |
| `v2x/` | `pdr` | Packet Delivery Ratio — should stay near **1.0** |
| `v2x/` | `mean_latency_ms` | Mean latency — should go **down** |
| `train/` | `explained_variance` | How well value function predicts returns — should go **up** |
| `train/` | `entropy_loss` | Exploration level — should stay around **-13.8** |
| `train/` | `approx_kl` | Policy update size — should stay below **0.05** |

---

## Exporting Charts & Data

To save all TensorBoard metrics as PNG images + CSV files:

```powershell
python agent/export_tb.py
```

Output saved to `agent/logs/tb_export/`:

```
tb_export/
├── charts/
│   ├── rollout_ep_rew_mean.png       ← Reward over time
│   ├── v2x_mean_latency_ms.png       ← Latency over time
│   ├── v2x_pdr.png                   ← Packet delivery ratio
│   ├── train_explained_variance.png  ← Value function quality
│   └── ... (10 more charts)
├── data/
│   ├── rollout_ep_rew_mean.csv       ← Raw numbers for each chart
│   └── ... (one CSV per metric)
└── summary/
    └── final_values_summary.csv      ← Final values for all runs, all metrics
```

> Re-run `export_tb.py` any time after more training to update the charts.

---

## How the RL Agent Works

### Observation Space
At each step the agent receives a `(20, 4)` matrix — one row per vehicle:
```
[ x_normalised, y_normalised, speed_normalised, neighbour_count_normalised ]
```
Inactive vehicle slots are zero-padded.

### Action Space
`MultiDiscrete([2] × 20)` — for each of the 20 vehicle slots:
- `0` → Use **V2I** (Base Station)
- `1` → Use **V2V** (Direct to nearest vehicle)

### Reward Function
```
reward = (1.0 × PDR) − (0.02 × mean_latency_ms) − (10.0 × collisions)
```
- **PDR** = fraction of packets successfully delivered this step
- High PDR is rewarded, high latency is penalised, collisions are heavily penalised

### Network Physics Model
| Mode | Success Rate | Latency |
|---|---|---|
| V2I | 99% always | ~20ms (Normal distribution) |
| V2V | 100% if neighbours ≤ 5, else 0% | ~2ms (Normal distribution) |

The agent learns to pick V2V in sparse traffic (low latency) and fall back to V2I in dense areas (avoid interference failures).

---

## File Reference

| File | What it does |
|---|---|
| `agent/train.py` | Entry point — trains PPO, evaluates, saves results |
| `agent/export_tb.py` | Exports TensorBoard data to PNG + CSV |
| `env/v2x_env.py` | Gymnasium env — wraps SUMO, computes rewards |
| `src/visualization/plot_results.py` | Plot eval CSV results |
| `src/simulation/sumo_data/map.sumocfg` | SUMO simulation config |
| `requirement.txt` | Python package dependencies |
