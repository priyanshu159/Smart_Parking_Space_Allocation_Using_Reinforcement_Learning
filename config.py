"""
config.py
=========
Central configuration for the Smart Parking Space Allocation RL project.

All hyperparameters, paths, and simulation settings live here so that
experiments are reproducible and easy to modify without touching core code.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# Seeds used for multi-seed evaluation (academic credibility)
EVAL_SEEDS = [42, 123, 456, 789, 999]

# ---------------------------------------------------------------------------
# Parking Lot Configuration
# ---------------------------------------------------------------------------
LOT_ROWS = 3          # Number of parking rows
LOT_COLS = 3          # Number of parking columns
# Total spaces = LOT_ROWS * LOT_COLS = 9 by default

# Entrance is at the top-left corner (row=0, col=0)
# Exit is at the bottom-right corner (row=LOT_ROWS-1, col=LOT_COLS-1)
# Distances are calculated as Manhattan distance from these anchors.

# ---------------------------------------------------------------------------
# Vehicle / Simulation Configuration
# ---------------------------------------------------------------------------
NUM_VEHICLES_PER_EPISODE = 20   # Vehicles generated each episode

# Parking duration classes (in minutes)
DURATION_SHORT_MAX   = 30       # 1–30 min  → "short"
DURATION_MEDIUM_MAX  = 90       # 31–90 min → "medium"
# > 90 min                      → "long"

DURATION_RANGES = {
    "short":  (5,  30),
    "medium": (31, 90),
    "long":   (91, 180),
}

# Probability of each duration class for generated vehicles
DURATION_CLASS_PROBS = {
    "short":  0.35,
    "medium": 0.45,
    "long":   0.20,
}

# Poisson arrival rate (avg vehicles per time unit in simulation)
ARRIVAL_RATE = 1.0

# ---------------------------------------------------------------------------
# Q-Learning Hyperparameters
# ---------------------------------------------------------------------------
LEARNING_RATE    = 0.1     # α — how much new info overrides old
DISCOUNT_FACTOR  = 0.95    # γ — importance of future rewards
EPSILON_START    = 1.0     # Initial exploration rate
EPSILON_MIN      = 0.05    # Minimum exploration rate
EPSILON_DECAY    = 0.995   # Multiplicative decay per episode

# ---------------------------------------------------------------------------
# Training Configuration
# ---------------------------------------------------------------------------
NUM_EPISODES = 1000        # Training episodes

# ---------------------------------------------------------------------------
# Reward Function Coefficients
# (See environment/parking_environment.py for the full formula)
# ---------------------------------------------------------------------------
REWARD_BASE_ALLOCATION    = 10.0   # +10 for any valid allocation
REWARD_DISTANCE_COEFF     = 5.0    # –5 × normalised_distance
REWARD_CONGESTION_PENALTY = 10.0   # –10 × zone_congestion_ratio
REWARD_UTILIZATION_BONUS  = 10.0   # +10 × utilisation_ratio

# ---------------------------------------------------------------------------
# Congestion Model
# ---------------------------------------------------------------------------
# The lot is divided into 4 zones (quadrants).
# Congestion in a zone = occupied_spaces / total_spaces_in_zone.
# Assigning to a high-congestion zone incurs the congestion penalty.

# Thresholds for discretising congestion (used in state encoding)
CONGESTION_LOW_THRESHOLD    = 0.33
CONGESTION_MEDIUM_THRESHOLD = 0.66

# ---------------------------------------------------------------------------
# State Encoding Thresholds
# ---------------------------------------------------------------------------
# Occupancy level (fraction of lot that is occupied):
OCCUPANCY_LOW_THRESHOLD    = 0.33
OCCUPANCY_MEDIUM_THRESHOLD = 0.66

# Distance discretisation boundaries (fraction of max possible distance):
DISTANCE_NEAR_THRESHOLD = 0.33
DISTANCE_MID_THRESHOLD  = 0.66
