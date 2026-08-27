"""
baselines/traditional_parking.py
==================================
Traditional (non-RL) parking allocation strategies.

These serve as baselines for comparison against the Q-Learning agent.
Both strategies use deterministic rules rather than learned policies.

NearestAvailableStrategy
------------------------
  Selects the free parking space with the smallest distance from the
  entrance (Manhattan distance).  Ties are broken by space ID (ascending).
  This mimics the intuitive human/naive strategy of "park as close to the
  entrance as possible."

RandomStrategy
--------------
  Selects a random free parking space.  Included as a sanity-check lower
  bound — a well-trained RL agent should comfortably outperform random.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
from typing import List, Optional

import numpy as np

from environment.parking_environment import ParkingEnvironment


# ---------------------------------------------------------------------------
# NearestAvailableStrategy
# ---------------------------------------------------------------------------

class NearestAvailableStrategy:
    """Assign the free space nearest to the entrance.

    This is the most common real-world heuristic: park as close to the
    entrance as possible regardless of congestion or future occupancy.

    Interface mirrors the RL agent's select_action so the simulator can
    use either interchangeably.
    """

    def select_action(self, env: ParkingEnvironment, vehicle=None) -> int:
        """Return the 0-based index of the nearest free space.

        Parameters
        ----------
        env     : ParkingEnvironment — current state of the lot.
        vehicle : Vehicle (unused by this strategy, included for interface parity).

        Returns
        -------
        action : 0-based index of the chosen space.

        Raises
        ------
        RuntimeError : If the lot is full (no valid actions).
        """
        free_spaces = [(s.dist_from_entrance, s.space_id, i)
                       for i, s in enumerate(env.spaces)
                       if not s.occupied]

        if not free_spaces:
            raise RuntimeError("NearestAvailableStrategy: parking lot is full.")

        # Sort by distance first, then space_id to break ties consistently
        free_spaces.sort(key=lambda x: (x[0], x[1]))
        best_index = free_spaces[0][2]  # 0-based index into env.spaces
        return best_index

    def __repr__(self) -> str:
        return "NearestAvailableStrategy()"


# ---------------------------------------------------------------------------
# RandomStrategy
# ---------------------------------------------------------------------------

class RandomStrategy:
    """Assign a random free parking space.

    Used as a lower-bound sanity check.  A trained RL agent should
    significantly outperform random allocation on the key metrics.

    Parameters
    ----------
    seed : Optional random seed for reproducibility.
    """

    def __init__(self, seed: Optional[int] = None):
        self._rng = np.random.RandomState(seed)

    def select_action(self, env: ParkingEnvironment, vehicle=None) -> int:
        """Return a random 0-based index from the set of free spaces.

        Parameters
        ----------
        env     : ParkingEnvironment — current state of the lot.
        vehicle : Vehicle (unused, included for interface parity).

        Returns
        -------
        action : 0-based index of the chosen space.

        Raises
        ------
        RuntimeError : If the lot is full (no valid actions).
        """
        valid = env.get_valid_actions()
        if not valid:
            raise RuntimeError("RandomStrategy: parking lot is full.")
        return int(self._rng.choice(valid))

    def __repr__(self) -> str:
        return "RandomStrategy()"
