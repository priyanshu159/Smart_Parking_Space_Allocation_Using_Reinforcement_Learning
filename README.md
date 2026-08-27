# Smart Parking Space Allocation Using Reinforcement Learning

> **Academic AI/ML Project** — A simulation-based parking management system that uses
> Q-Learning to assign parking spaces optimally, minimising search distance and congestion.

---

## 📋 Table of Contents

1. [Project Objective](#1-project-objective)
2. [Problem Statement](#2-problem-statement)
3. [Proposed Solution](#3-proposed-solution)
4. [RL Formulation](#4-rl-formulation)
5. [Environment Design](#5-environment-design)
6. [Q-Learning Algorithm](#6-q-learning-algorithm)
7. [Architecture](#7-architecture)
8. [Project Structure](#8-project-structure)
9. [Installation](#9-installation)
10. [How to Run](#10-how-to-run)
11. [Results](#11-results)
12. [Traditional vs RL Comparison](#12-traditional-vs-rl-comparison)
13. [Limitations](#13-limitations)
14. [Future Scope](#14-future-scope)

---

## 1. Project Objective

Develop an AI-based parking management system that **automatically assigns the most
suitable parking space** to an incoming vehicle, using Reinforcement Learning (Q-Learning).

The system minimises:
- Unnecessary vehicle movement inside the lot
- Parking-search distance
- Waiting / search time
- Zone congestion

And maximises:
- Parking space utilisation

---

## 2. Problem Statement

In traditional parking systems, vehicles either enter randomly or choose the first
available space.  This leads to:

- Inefficient use of parking spaces (some areas overloaded, others empty)
- High search distances for drivers
- Congestion hotspots inside the lot
- Increased emissions and driver frustration

A smarter allocation strategy — one that **learns from experience** — can significantly
improve these metrics.

---

## 3. Proposed Solution

We simulate a parking lot and train a Q-Learning agent that:

1. Observes the **current state** of the parking lot (occupancy, congestion, distance).
2. **Selects a parking space** for each arriving vehicle.
3. Receives a **reward** based on how good the assignment was.
4. Updates its internal Q-table to improve future decisions.

After sufficient training, the agent outperforms the traditional *nearest-available*
heuristic on key metrics.

The first version is **100% simulation-based** — no physical sensors, cameras, IoT
hardware, GPS, or external APIs are required.

---

## 4. RL Formulation

### What is Reinforcement Learning?

Reinforcement Learning is a machine-learning paradigm where an **agent** interacts with
an **environment**, takes **actions**, and receives **rewards**.  The agent learns to
maximise its cumulative reward through trial and error.

### Agent
The RL agent is the **Q-Learning controller** that decides which parking space to assign
to each arriving vehicle.

### Environment
The **simulated parking lot** — a grid of parking spaces.  The environment tracks which
spaces are occupied, the incoming vehicle, and computes rewards.

### State
The state captures the current parking situation as a **discrete 4-tuple**:

```
state = (occupancy_level, congestion_level, duration_class, nearest_free_dist)
```

| Component | Values | Meaning |
|---|---|---|
| `occupancy_level` | 0/1/2 | Low (<33%) / Medium (33–66%) / High (>66%) of lot occupied |
| `congestion_level` | 0/1/2 | Worst-zone congestion: Low / Medium / High |
| `duration_class` | 0/1/2 | Short (≤30 min) / Medium (30–90 min) / Long (>90 min) |
| `nearest_free_dist` | 0/1/2 | Distance to closest free space: Near / Mid / Far |

This gives a manageable Q-table of **3⁴ × 9 = 729 entries** (for a 3×3 lot).

Continuous values are discretised as follows:
- **Occupancy ratio** (0→1): split at 33% and 66% thresholds.
- **Congestion ratio** (0→1): split at 33% and 66% thresholds.
- **Duration**: ≤30 min = short, ≤90 min = medium, else long.
- **Normalised distance**: split at 33% and 66% of max possible Manhattan distance.

### Action
The agent selects one **free parking space** for the arriving vehicle.  Invalid
(occupied) spaces are excluded via action masking.

### Reward Function

```
reward = REWARD_BASE_ALLOCATION
       − REWARD_DISTANCE_COEFF     × normalised_distance
       − REWARD_CONGESTION_PENALTY × zone_congestion_ratio
       + REWARD_UTILISATION_BONUS  × current_utilisation_ratio
```

Default coefficients (configurable in `config.py`):

| Coefficient | Default |
|---|---|
| `REWARD_BASE_ALLOCATION` | +10 |
| `REWARD_DISTANCE_COEFF` | 5 (→ penalty up to −5) |
| `REWARD_CONGESTION_PENALTY` | 10 (→ penalty up to −10) |
| `REWARD_UTILISATION_BONUS` | 10 (→ bonus up to +10) |

This rewards assignments that are:
- ✅ Close to the entrance (low distance penalty)
- ✅ In low-congestion zones
- ✅ Made when the lot is well-utilised

---

## 5. Environment Design

### Parking Lot Grid

Default configuration: **3 rows × 3 columns = 9 spaces**

```
  Entrance →
  [ 1 ] [ 2 ] [ 3 ]
  [ 4 ] [ 5 ] [ 6 ]
  [ 7 ] [ 8 ] [ 9 ]
                   → Exit
```

- **Entrance**: top-left corner (row 0, col 0)
- **Exit**: bottom-right corner (row 2, col 2)
- **Distance**: Manhattan distance (`|Δrow| + |Δcol|`)

### Congestion Model

The lot is divided into **4 quadrant zones**.  Zone congestion is calculated as:

```
zone_congestion = occupied_spaces_in_zone / total_spaces_in_zone
```

Assigning a vehicle to a high-congestion zone incurs the congestion penalty.
The model is **deterministic and explainable**.

### Vehicle Arrivals

- Vehicles arrive according to a **Poisson process** (exponential inter-arrival times).
- Each vehicle's duration is sampled from one of three classes:
  - Short (5–30 min): 35% probability
  - Medium (31–90 min): 45% probability
  - Long (91–180 min): 20% probability

---

## 6. Q-Learning Algorithm

Q-Learning is a **model-free, off-policy** temporal-difference learning algorithm.

### Update Rule

```
Q(s, a) ← Q(s, a) + α · [r + γ · max_a' Q(s', a') − Q(s, a)]
```

where:
- `α` (learning rate) = 0.1 — how much new information overrides old
- `γ` (discount factor) = 0.95 — importance of future rewards
- `r` = immediate reward
- `max_a' Q(s', a')` = best Q-value in the next state (bootstrapping)

### Exploration vs Exploitation (ε-Greedy)

| With probability ε | Explore: pick a random free space |
|---|---|
| With probability 1−ε | Exploit: pick the space with highest Q(s, a) |

Epsilon starts at 1.0 (full exploration) and decays multiplicatively after each episode:

```
ε ← max(ε_min, ε × ε_decay)
```

Default: ε_decay = 0.995, ε_min = 0.05

### Future Extension: DQN

The project is structured to allow a Deep Q-Network replacement:
- Replace `QLearningAgent` with a neural network Q-function.
- Replace the `defaultdict` Q-table with experience replay + target network.
- The environment, simulator, and evaluation pipeline remain unchanged.

---

## 7. Architecture

```
Vehicle arrives
      │
      ▼
State Encoding ──── occupancy_level
      │         ──── congestion_level
      │         ──── duration_class
      │         ──── nearest_free_dist
      │
      ▼
QLearningAgent.select_action(state, valid_actions)
      │   (ε-greedy with action masking)
      │
      ▼
ParkingEnvironment.step(action, vehicle)
      │
      ├── Assign vehicle to space
      ├── Compute reward
      │     base_allocation
      │   - distance_penalty
      │   - congestion_penalty
      │   + utilisation_bonus
      │
      ▼
QLearningAgent.update(s, a, r, s', done)
      │   Q(s,a) ← Q(s,a) + α[r + γ max Q(s',·) − Q(s,a)]
      │
      ▼
TrainingHistory records metrics
      │
      ▼
ParkingPlotter generates plots → results/plots/
```

---

## 8. Project Structure

```
smart_parking_rl/
│
├── README.md                  ← This file
├── requirements.txt           ← Python dependencies
├── config.py                  ← All hyperparameters and settings
├── main.py                    ← CLI entry point (train / evaluate / all / demo)
│
├── environment/
│   ├── __init__.py
│   └── parking_environment.py ← ParkingSpace + ParkingEnvironment
│
├── agent/
│   ├── __init__.py
│   └── q_learning_agent.py    ← Tabular Q-Learning agent
│
├── simulation/
│   ├── __init__.py
│   ├── vehicle.py             ← Vehicle dataclass
│   └── simulator.py           ← Episode runner + vehicle generator
│
├── baselines/
│   ├── __init__.py
│   └── traditional_parking.py ← NearestAvailableStrategy, RandomStrategy
│
├── training/
│   ├── __init__.py
│   └── train.py               ← Training loop + TrainingHistory
│
├── evaluation/
│   ├── __init__.py
│   └── evaluate.py            ← Multi-seed evaluation + comparison
│
├── visualization/
│   ├── __init__.py
│   └── plots.py               ← All Matplotlib visualisations
│
├── dashboard/
│   └── app.py                 ← Streamlit interactive dashboard
│
├── models/                    ← Saved Q-tables (auto-created)
├── results/
│   └── plots/                 ← Generated figures (auto-created)
│
└── tests/
    ├── __init__.py
    ├── test_environment.py    ← Environment unit tests
    ├── test_agent.py          ← Agent unit tests
    └── test_simulation.py     ← Simulation unit tests
```

---

## 9. Installation

### Prerequisites
- Python 3.10 or higher
- pip

### Setup

```bash
# 1. Navigate to the project
cd smart_parking_rl

# 2. Create a virtual environment (recommended)
python -m venv venv

# Windows activation:
venv\Scripts\activate

# macOS / Linux activation:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 10. How to Run

All commands are run from inside the `smart_parking_rl/` directory.

### Train the Q-Learning Agent

```bash
python main.py --mode train
```

This trains for 1000 episodes (default), saves the Q-table to `models/q_table.pkl`,
and generates training plots in `results/plots/`.

**Common options:**

```bash
# Custom configuration
python main.py --mode train --episodes 2000 --rows 4 --cols 4 --vehicles 25 --seed 42

# Quick test run
python main.py --mode train --episodes 200
```

### Evaluate (RL vs Traditional)

```bash
python main.py --mode evaluate
```

Loads the saved Q-table, runs both strategies across 5 seeds, and prints a
comparison table with percentage improvements.

### Full Pipeline (Train + Evaluate + All Plots)

```bash
python main.py --mode all
```

### Demo (Single Vehicle Allocation)

```bash
python main.py --mode demo
```

Shows the parking lot, assigns one vehicle, and prints the result.

### Run Unit Tests

```bash
pytest tests/ -v
```

### Run Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

Opens an interactive browser dashboard at `http://localhost:8501`.

---

## 11. Results

> **Important:** Results are experimentally generated by running the simulation.
> They are NOT hard-coded or fabricated.
> Your results will vary based on hyperparameters, lot size, and random seed.

After running `python main.py --mode all`, generated plots are saved to `results/plots/`:

| File | Content |
|---|---|
| `01_training_rewards.png` | Raw episode rewards + moving average |
| `02_epsilon_decay.png` | ε decay over training episodes |
| `03_search_distance_training.png` | Average search distance during training |
| `04_congestion_training.png` | Average congestion during training |
| `05_utilisation_training.png` | Space utilisation during training |
| `06_comparison.png` | RL vs Traditional bar charts |
| `07_parking_lot.png` | Parking lot occupancy grid |

**What to expect from training:**
- The reward curve should show a general upward trend as the agent learns.
- Epsilon decays from 1.0 to ~0.05 over 1000 episodes.
- The Q-table will visit 30–80 unique states (for a 3×3 lot).

---

## 12. Traditional vs RL Comparison

The **Nearest-Available** strategy always assigns the free space closest to the entrance.
While simple, it ignores:
- Zone congestion (can overload certain areas)
- Future utilisation patterns

The **Q-Learning agent** learns to balance:
- Distance (closer is better)
- Congestion (spreading vehicles across zones)
- Utilisation (keeping the lot efficiently used)

The evaluation runs both strategies across seeds `[42, 123, 456, 789, 999]` and
reports **mean ± standard deviation** for academic credibility.

Percentage improvement is computed as:
- For distance/congestion (lower = better): `((traditional − RL) / traditional) × 100`
- For utilisation (higher = better): `((RL − traditional) / traditional) × 100`

---

## 13. Limitations

- **Tabular Q-Learning scales poorly** to large parking lots (many spaces → large
  action/state space).  A DQN would be needed for lots with 50+ spaces.
- **No time dynamics** — the current simulation allocates vehicles sequentially without
  modelling real-time departures mid-episode.
- **No sensor noise** — real-world implementations would need to handle noisy
  occupancy data.
- **Simplified congestion model** — real congestion is more complex than zone ratios.
- **No vehicle heterogeneity** beyond duration class (e.g., no EV charging spots,
  disabled bays, or size differences).

---

## 14. Future Scope

The following are **planned future enhancements** — they are NOT currently implemented:

1. **Real-time occupancy detection** using cameras, ultrasonic sensors, or computer vision.
2. **Mobile application** for drivers to receive their assigned space before entering.
3. **In-lot navigation** — GPS-guided route to the assigned space.
4. **Parking availability prediction** using historical data and ML models.
5. **EV charging space allocation** — route EVs to available chargers first.
6. **Multi-lot smart city integration** — coordinate across multiple parking facilities.
7. **DQN-based agent** — replace tabular Q-Learning with a deep neural network for
   scalability to large lots.
8. **Real-time traffic data integration** — consider external congestion when allocating.

---

## Acknowledgements

This project was developed as an academic AI/ML implementation demonstrating:
- Reinforcement Learning (Q-Learning) in a practical domain
- Simulation-based experimentation
- Comparison of learned vs. heuristic strategies

All results are generated experimentally from the simulation engine.

---

*For questions about the implementation, refer to the inline code comments and
docstrings in each module — every RL-specific decision is documented.*
