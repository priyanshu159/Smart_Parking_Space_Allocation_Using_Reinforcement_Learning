"""
environment/parking_environment.py
===================================
Core parking lot environment for the Smart Parking RL project.

This module defines:
  - ParkingSpace  : Dataclass representing one parking slot.
  - ParkingEnvironment : The RL environment (reset/step/reward/state).

State Encoding (tabular Q-Learning requires a finite, discrete state):
----------------------------------------------------------------------
We represent the environment as a tuple of 4 discrete integers:

  state = (occupancy_level, congestion_level, duration_class, nearest_free_dist)

  1. occupancy_level    — fraction of the lot that is currently occupied
       0 = low    (< 33 %)
       1 = medium (33 %–66 %)
       2 = high   (> 66 %)

  2. congestion_level   — worst-case zone congestion (zone = quadrant of the lot)
       0 = low    (< 33 % of zone spaces occupied)
       1 = medium (33 %–66 %)
       2 = high   (> 66 %)

  3. duration_class     — expected parking duration of the arriving vehicle
       0 = short  (≤ 30 min)
       1 = medium (31–90 min)
       2 = long   (> 90 min)

  4. nearest_free_dist  — normalised distance from entrance to closest free space
       0 = near   (≤ 33 % of max possible distance)
       1 = mid    (33 %–66 %)
       2 = far    (> 66 %)

This gives a Q-table of size: 3 × 3 × 3 × 3 × (num_spaces) = 81 × 9 = 729 entries.

Reward Function:
----------------
  reward = REWARD_BASE_ALLOCATION
         - REWARD_DISTANCE_COEFF     * normalised_distance_to_assigned_space
         - REWARD_CONGESTION_PENALTY * zone_congestion_of_assigned_space
         + REWARD_UTILIZATION_BONUS  * current_utilisation_ratio

  All coefficients are defined in config.py.

Congestion Model:
-----------------
  The lot is divided into 4 quadrants (top-left, top-right, bottom-left,
  bottom-right).  Congestion for each zone = (occupied_spaces_in_zone /
  total_spaces_in_zone).  We penalise assigning a vehicle to a high-congestion
  zone.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

import config


# ---------------------------------------------------------------------------
# ParkingSpace
# ---------------------------------------------------------------------------

@dataclass
class ParkingSpace:
    """Represents a single parking slot in the lot.

    Attributes
    ----------
    space_id             : Unique integer ID (1-indexed for human display).
    row                  : Row index in the grid (0-indexed).
    col                  : Column index in the grid (0-indexed).
    dist_from_entrance   : Manhattan distance from entrance cell (0,0).
    dist_from_exit       : Manhattan distance from exit cell (rows-1, cols-1).
    occupied             : True if a vehicle is currently parked here.
    vehicle_id           : ID of the parked vehicle, or None.
    remaining_duration   : Minutes remaining for the parked vehicle, or 0.
    """
    space_id: int
    row: int
    col: int
    dist_from_entrance: int
    dist_from_exit: int
    occupied: bool = False
    vehicle_id: Optional[str] = None
    remaining_duration: float = 0.0

    def __repr__(self) -> str:
        status = f"V{self.vehicle_id}" if self.occupied else "FREE"
        return (f"Space({self.space_id} r{self.row}c{self.col} "
                f"d_ent={self.dist_from_entrance} [{status}])")


# ---------------------------------------------------------------------------
# ParkingEnvironment
# ---------------------------------------------------------------------------

class ParkingEnvironment:
    """Simulated parking lot environment for reinforcement learning.

    The environment follows a step-based interface similar to OpenAI Gym:
      - reset()  → initial state
      - step(action) → (next_state, reward, done, info)

    Parameters
    ----------
    rows : int
        Number of parking rows.
    cols : int
        Number of parking columns.
    """

    def __init__(self, rows: int = config.LOT_ROWS, cols: int = config.LOT_COLS):
        if rows < 1 or cols < 1:
            raise ValueError("Parking lot must have at least 1 row and 1 column.")

        self.rows = rows
        self.cols = cols
        self.num_spaces = rows * cols

        # Maximum possible Manhattan distance (entrance to exit)
        self.max_distance = (rows - 1) + (cols - 1)

        # Build the parking spaces grid
        self.spaces: List[ParkingSpace] = self._build_spaces()

        # Current incoming vehicle (set before calling step)
        self.current_vehicle = None

        # Episode-level metrics
        self._reset_metrics()

    # ------------------------------------------------------------------
    # Build / Reset
    # ------------------------------------------------------------------

    def _build_spaces(self) -> List[ParkingSpace]:
        """Create all ParkingSpace objects with pre-computed distances.

        Entrance anchor : (row=0, col=0)   — top-left corner.
        Exit    anchor  : (row=rows-1, col=cols-1) — bottom-right corner.
        Distance        : Manhattan distance (|Δrow| + |Δcol|).
        """
        spaces = []
        for r in range(self.rows):
            for c in range(self.cols):
                sid = r * self.cols + c + 1          # 1-indexed
                d_entrance = r + c                    # Manhattan from (0,0)
                d_exit = (self.rows - 1 - r) + (self.cols - 1 - c)
                spaces.append(ParkingSpace(
                    space_id=sid,
                    row=r,
                    col=c,
                    dist_from_entrance=d_entrance,
                    dist_from_exit=d_exit,
                    occupied=False,
                    vehicle_id=None,
                    remaining_duration=0.0,
                ))
        return spaces

    def reset(self, seed: Optional[int] = None) -> Tuple[int, ...]:
        """Reset the environment to an empty parking lot.

        Returns
        -------
        state : tuple — encoded state (all zeros = empty lot, short vehicle).
        """
        if seed is not None:
            np.random.seed(seed)

        for space in self.spaces:
            space.occupied = False
            space.vehicle_id = None
            space.remaining_duration = 0.0

        self.current_vehicle = None
        self._reset_metrics()
        return self._encode_state(duration_class=0)

    def _reset_metrics(self):
        """Initialise episode-level metric accumulators."""
        self.episode_search_distances: List[float] = []
        self.episode_rewards: List[float] = []
        self.episode_congestion: List[float] = []

    # ------------------------------------------------------------------
    # State Encoding
    # ------------------------------------------------------------------

    def get_occupancy_ratio(self) -> float:
        """Fraction of spaces that are currently occupied."""
        if self.num_spaces == 0:
            return 0.0
        occupied_count = sum(1 for s in self.spaces if s.occupied)
        return occupied_count / self.num_spaces

    def _discretise_ratio(self, ratio: float,
                          low_thresh: float, high_thresh: float) -> int:
        """Map a continuous [0,1] ratio to {0=low, 1=medium, 2=high}."""
        if ratio <= low_thresh:
            return 0
        elif ratio <= high_thresh:
            return 1
        else:
            return 2

    def _compute_zone_congestion(self) -> Dict[int, float]:
        """Compute congestion ratio per quadrant zone.

        Zones (0-indexed quadrant number):
          0 = top-left,   1 = top-right
          2 = bottom-left, 3 = bottom-right

        Returns
        -------
        Dict[zone_id, congestion_ratio]
        """
        mid_row = self.rows / 2
        mid_col = self.cols / 2

        zone_occupied = {0: 0, 1: 0, 2: 0, 3: 0}
        zone_total    = {0: 0, 1: 0, 2: 0, 3: 0}

        for s in self.spaces:
            top  = s.row < mid_row
            left = s.col < mid_col
            zone = (0 if top and left else
                    1 if top and not left else
                    2 if not top and left else 3)
            zone_total[zone] += 1
            if s.occupied:
                zone_occupied[zone] += 1

        congestion = {}
        for z in range(4):
            congestion[z] = (zone_occupied[z] / zone_total[z]
                             if zone_total[z] > 0 else 0.0)
        return congestion

    def get_max_zone_congestion(self) -> float:
        """Return the highest zone congestion ratio in the lot."""
        congestion = self._compute_zone_congestion()
        return max(congestion.values()) if congestion else 0.0

    def _encode_state(self, duration_class: int) -> Tuple[int, ...]:
        """Encode the current parking state as a discrete tuple.

        Parameters
        ----------
        duration_class : {0=short, 1=medium, 2=long}

        Returns
        -------
        state : (occupancy_level, congestion_level, duration_class,
                 nearest_free_dist)
        """
        # 1. Occupancy level
        occ_ratio = self.get_occupancy_ratio()
        occ_level = self._discretise_ratio(
            occ_ratio,
            config.OCCUPANCY_LOW_THRESHOLD,
            config.OCCUPANCY_MEDIUM_THRESHOLD,
        )

        # 2. Congestion level (worst zone)
        max_cong = self.get_max_zone_congestion()
        cong_level = self._discretise_ratio(
            max_cong,
            config.CONGESTION_LOW_THRESHOLD,
            config.CONGESTION_MEDIUM_THRESHOLD,
        )

        # 3. Duration class (passed in from vehicle)
        dur_class = int(duration_class)

        # 4. Nearest free space distance (normalised)
        free_spaces = [s for s in self.spaces if not s.occupied]
        if free_spaces:
            min_dist = min(s.dist_from_entrance for s in free_spaces)
            norm_dist = min_dist / max(self.max_distance, 1)
        else:
            norm_dist = 1.0  # lot full
        near_dist = self._discretise_ratio(
            norm_dist,
            config.DISTANCE_NEAR_THRESHOLD,
            config.DISTANCE_MID_THRESHOLD,
        )

        return (occ_level, cong_level, dur_class, near_dist)

    def get_state(self, vehicle=None) -> Tuple[int, ...]:
        """Return the current discrete state for the given vehicle.

        Parameters
        ----------
        vehicle : Vehicle | None
            If provided, uses vehicle.duration_class for encoding.
        """
        if vehicle is not None:
            duration_class = vehicle.duration_class
        else:
            duration_class = 0
        return self._encode_state(duration_class)

    # ------------------------------------------------------------------
    # Valid Actions
    # ------------------------------------------------------------------

    def get_valid_actions(self) -> List[int]:
        """Return list of action indices (0-based) for free spaces,
        sorted from nearest-to-entrance to farthest.

        Sorting guarantees a predictable allocation pattern:
        the agent always sees near spaces as lower-numbered candidates,
        so the Q-table learns a consistent near-first preference.
        """
        free = [(i, s.dist_from_entrance, s.space_id)
                for i, s in enumerate(self.spaces)
                if not s.occupied]
        # Sort by distance first, then space_id to break ties consistently
        free.sort(key=lambda x: (x[1], x[2]))
        return [i for i, _, _ in free]

    def is_full(self) -> bool:
        """Return True if every parking space is occupied."""
        return all(s.occupied for s in self.spaces)

    # ------------------------------------------------------------------
    # Step (Execute Action)
    # ------------------------------------------------------------------

    def step(self, action: int, vehicle) -> Tuple[Tuple, float, bool, dict]:
        """Assign a vehicle to the chosen parking space.

        Parameters
        ----------
        action  : int — 0-based index into self.spaces.
        vehicle : Vehicle — the vehicle being allocated.

        Returns
        -------
        next_state : tuple — encoded state after allocation.
        reward     : float — reward for this allocation.
        done       : bool  — True if lot is now full or vehicle is last.
        info       : dict  — auxiliary information for logging.
        """
        info: dict = {}

        # ---- Validate action ----
        if action < 0 or action >= self.num_spaces:
            reward = -config.REWARD_CONGESTION_PENALTY * 2  # heavy penalty
            info["error"] = f"Action {action} out of range [0, {self.num_spaces-1}]"
            next_state = self.get_state(vehicle)
            return next_state, reward, False, info

        space = self.spaces[action]

        if space.occupied:
            # Invalid action: space already taken → heavy penalty, no state change
            reward = -config.REWARD_CONGESTION_PENALTY * 2
            info["error"] = f"Space {space.space_id} already occupied."
            info["invalid_action"] = True
            next_state = self.get_state(vehicle)
            return next_state, reward, False, info

        # ---- Execute allocation ----
        space.occupied = True
        space.vehicle_id = vehicle.vehicle_id
        space.remaining_duration = vehicle.expected_duration

        # ---- Compute reward components ----
        reward, reward_info = self._compute_reward(space, vehicle)
        info.update(reward_info)

        # ---- Record episode metrics ----
        search_dist = space.dist_from_entrance
        self.episode_search_distances.append(search_dist)
        self.episode_rewards.append(reward)
        self.episode_congestion.append(self.get_max_zone_congestion())

        # ---- Encode next state ----
        next_state = self.get_state(vehicle)

        # ---- Is the lot full? ----
        done = self.is_full()

        info["assigned_space"] = space.space_id
        info["search_distance"] = search_dist
        info["utilisation"] = self.get_occupancy_ratio()

        return next_state, reward, done, info

    # ------------------------------------------------------------------
    # Reward Function
    # ------------------------------------------------------------------

    def _compute_reward(self, space: ParkingSpace, vehicle) -> Tuple[float, dict]:
        """Compute the reward for assigning *vehicle* to *space*.

        Formula
        -------
        reward = REWARD_BASE_ALLOCATION
               - REWARD_DISTANCE_COEFF     × normalised_distance
               - REWARD_CONGESTION_PENALTY × zone_congestion
               + REWARD_UTILIZATION_BONUS  × utilisation_ratio

        All coefficients come from config.py.

        Returns
        -------
        (reward, info_dict)
        """
        # Normalised distance from entrance to assigned space
        norm_dist = (space.dist_from_entrance / max(self.max_distance, 1))

        # --- FIX 3: Zero penalty for nearest available space ---------------
        # Find the minimum distance among all FREE spaces (before this allocation).
        # We use dist_from_entrance of the assigned space itself; if it equals the
        # minimum-possible non-zero distance we give 0 penalty.
        free_dists = [s.dist_from_entrance
                      for s in self.spaces
                      if not s.occupied or s.space_id == space.space_id]
        min_free_dist = min(free_dists) if free_dists else 0
        max_free_dist = max(free_dists) if free_dists else self.max_distance
        dist_range = max(max_free_dist - min_free_dist, 1)

        # Relative penalty: 0.0 for the nearest available space,
        # 1.0 for the farthest available space.
        relative_dist_penalty = (space.dist_from_entrance - min_free_dist) / dist_range
        # -----------------------------------------------------------------------

        # Zone congestion of the assigned space
        zone_congestion = self._get_zone_congestion(space)

        # Current lot utilisation (after assignment)
        utilisation = self.get_occupancy_ratio()

        # Compose reward
        reward = (
            config.REWARD_BASE_ALLOCATION
            - config.REWARD_DISTANCE_COEFF     * relative_dist_penalty
            - config.REWARD_CONGESTION_PENALTY * zone_congestion
            + config.REWARD_UTILIZATION_BONUS  * utilisation
        )

        info = {
            "reward_base":         config.REWARD_BASE_ALLOCATION,
            "reward_dist_penalty": -config.REWARD_DISTANCE_COEFF * relative_dist_penalty,
            "reward_cong_penalty": -config.REWARD_CONGESTION_PENALTY * zone_congestion,
            "reward_util_bonus":   config.REWARD_UTILIZATION_BONUS * utilisation,
            "norm_distance":       round(norm_dist, 4),
            "relative_dist":       round(relative_dist_penalty, 4),
            "zone_congestion":     round(zone_congestion, 4),
            "utilisation":         round(utilisation, 4),
        }
        return reward, info

    def _get_zone_congestion(self, space: ParkingSpace) -> float:
        """Return the congestion ratio of the quadrant containing *space*."""
        mid_row = self.rows / 2
        mid_col = self.cols / 2
        top  = space.row < mid_row
        left = space.col < mid_col
        zone = (0 if top and left else
                1 if top and not left else
                2 if not top and left else 3)
        return self._compute_zone_congestion()[zone]

    # ------------------------------------------------------------------
    # Space Management
    # ------------------------------------------------------------------

    def release_space(self, space_id: int) -> bool:
        """Free a parking space when a vehicle departs.

        Parameters
        ----------
        space_id : 1-indexed space ID.

        Returns
        -------
        True if space was freed, False if ID not found.
        """
        for space in self.spaces:
            if space.space_id == space_id:
                space.occupied = False
                space.vehicle_id = None
                space.remaining_duration = 0.0
                return True
        return False

    def pre_occupy(self, fraction: float, rng: np.random.RandomState) -> None:
        """Randomly pre-occupy a fraction of spaces (for varied episode starts).

        Parameters
        ----------
        fraction : float in [0, 1].
        rng      : NumPy RandomState for reproducibility.
        """
        n_occupy = max(0, min(int(fraction * self.num_spaces), self.num_spaces - 1))
        indices = rng.choice(self.num_spaces, size=n_occupy, replace=False)
        for idx in indices:
            self.spaces[idx].occupied = True
            self.spaces[idx].vehicle_id = f"PRE{idx}"
            self.spaces[idx].remaining_duration = rng.randint(5, 60)

    # ------------------------------------------------------------------
    # Episode Metrics
    # ------------------------------------------------------------------

    def get_episode_metrics(self) -> dict:
        """Return aggregate metrics for the current episode."""
        dists = self.episode_search_distances
        congs = self.episode_congestion
        return {
            "avg_search_distance": float(np.mean(dists)) if dists else 0.0,
            "min_search_distance": float(np.min(dists))  if dists else 0.0,
            "max_search_distance": float(np.max(dists))  if dists else 0.0,
            "total_search_distance": float(np.sum(dists)) if dists else 0.0,
            "avg_congestion":      float(np.mean(congs)) if congs else 0.0,
            "utilisation":         self.get_occupancy_ratio(),
            "num_allocations":     len(dists),
        }

    # ------------------------------------------------------------------
    # Visual Representation
    # ------------------------------------------------------------------

    def render(self, highlight_space_id: Optional[int] = None) -> str:
        """Return a text grid of the parking lot.

        Legend:
          [ F ]  = free
          [ V ]  = occupied
          [*N*]  = highlighted (newly assigned)
        """
        lines = []
        lines.append("\n  Entrance (↓)\n")
        for r in range(self.rows):
            row_str = "  "
            for c in range(self.cols):
                space = self.spaces[r * self.cols + c]
                sid = space.space_id
                if sid == highlight_space_id:
                    cell = f"[*{sid:2d}*]"
                elif space.occupied:
                    cell = f"[ V{sid:2d}]"
                else:
                    cell = f"[ F{sid:2d}]"
                row_str += cell + " "
            lines.append(row_str)
        lines.append("\n  Exit (↓ bottom-right)\n")
        return "\n".join(lines)

    def __repr__(self) -> str:
        occ = sum(1 for s in self.spaces if s.occupied)
        return (f"ParkingEnvironment({self.rows}x{self.cols}, "
                f"{occ}/{self.num_spaces} occupied)")
