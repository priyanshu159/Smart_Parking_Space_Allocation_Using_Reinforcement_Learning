"""
agent/q_learning_agent.py
==========================
Tabular Q-Learning agent for the Smart Parking RL project.

Q-Learning Algorithm (Watkins, 1989)
--------------------------------------
Standard off-policy TD control update rule:

    Q(s, a) ← Q(s, a) + α · [r + γ · max_a' Q(s', a') − Q(s, a)]

where:
    α (learning_rate)   — how much new information overrides old estimates.
    γ (discount_factor) — how much future rewards are valued vs immediate.
    r                   — immediate reward received.
    s                   — current state.
    a                   — action taken.
    s'                  — next state.
    a'                  — best action in s' (greedy).

Exploration vs Exploitation (Epsilon-Greedy)
--------------------------------------------
At each step the agent either:
  - Explores (probability ε)  : picks a random valid action.
  - Exploits (probability 1-ε): picks the action with highest Q(s, ·).

Epsilon decays multiplicatively after each episode:
    ε ← max(ε · decay, ε_min)

This ensures the agent explores widely early in training and converges
to exploitation as the Q-table matures.

Q-Table Storage
---------------
We use a Python defaultdict keyed by state tuples.  Each value is a
NumPy array of length num_actions (= num_parking_spaces).  Absent
(state, action) pairs default to 0.0, which is correct for Q-Learning
initialisation (optimistic initialisation is an alternative but neutral
initialisation suffices here).

Action Masking
--------------
Valid actions are always passed to select_action().  The agent only
considers the Q-values of valid (free) spaces, so it can never learn
to pick an occupied space during normal operation.

Future Extension: DQN
---------------------
To extend to DQN, replace this class with a neural network that:
  - Takes the raw feature vector as input.
  - Outputs Q-values for all actions.
  - Uses experience replay and a target network.
The environment and training pipeline remain unchanged.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
from collections import defaultdict
from typing import List, Optional, Tuple

import numpy as np

import config


class QLearningAgent:
    """Tabular Q-Learning agent for parking space allocation.

    Parameters
    ----------
    num_actions     : Total number of parking spaces (action space size).
    learning_rate   : α — step size for Q-value update.
    discount_factor : γ — future reward discount.
    epsilon         : Initial exploration probability.
    epsilon_min     : Minimum exploration probability after decay.
    epsilon_decay   : Multiplicative decay factor per episode.
    """

    def __init__(
        self,
        num_actions:     int,
        learning_rate:   float = config.LEARNING_RATE,
        discount_factor: float = config.DISCOUNT_FACTOR,
        epsilon:         float = config.EPSILON_START,
        epsilon_min:     float = config.EPSILON_MIN,
        epsilon_decay:   float = config.EPSILON_DECAY,
    ):
        if num_actions < 1:
            raise ValueError("num_actions must be at least 1.")

        self.num_actions     = num_actions
        self.learning_rate   = learning_rate
        self.discount_factor = discount_factor
        self.epsilon         = epsilon
        self.epsilon_min     = epsilon_min
        self.epsilon_decay   = epsilon_decay

        # Q-table: state_tuple → np.array of shape (num_actions,)
        # defaultdict ensures unseen states start at 0
        self.q_table: defaultdict = defaultdict(
            lambda: np.zeros(self.num_actions, dtype=np.float64)
        )

        # Training history (populated by training loop)
        self.episode_rewards:   List[float] = []
        self.epsilon_history:   List[float] = []

    # ------------------------------------------------------------------
    # Action Selection (Epsilon-Greedy with Action Masking)
    # ------------------------------------------------------------------

    def select_action(
        self,
        state: tuple,
        valid_actions: List[int],
        greedy: bool = False,
    ) -> int:
        """Select a parking space using ε-greedy policy with action masking.

        Parameters
        ----------
        state         : Current encoded state tuple.
        valid_actions : List of free space indices (0-based).
        greedy        : If True, always exploit (ε = 0), used for evaluation.

        Returns
        -------
        action : int — chosen 0-based space index.

        Raises
        ------
        ValueError : If valid_actions is empty.
        """
        if not valid_actions:
            raise ValueError("No valid actions available — parking lot is full.")

        # Exploration: random choice among free spaces
        if not greedy and np.random.random() < self.epsilon:
            return int(np.random.choice(valid_actions))

        # Exploitation: best Q-value among free spaces only (action masking)
        q_values = self.q_table[state]
        # Only look at valid action indices
        valid_q = [(q_values[a], a) for a in valid_actions]
        best_q, best_action = max(valid_q, key=lambda x: x[0])

        # Break ties randomly
        best_value = best_q
        best_actions = [a for q, a in valid_q if q == best_value]
        return int(np.random.choice(best_actions))

    # ------------------------------------------------------------------
    # Q-Table Update
    # ------------------------------------------------------------------

    def update(
        self,
        state:        tuple,
        action:       int,
        reward:       float,
        next_state:   tuple,
        next_valid:   List[int],
        done:         bool,
    ) -> float:
        """Apply the Q-learning update rule.

        Q(s, a) ← Q(s, a) + α · [r + γ · max_a' Q(s', a') − Q(s, a)]

        Parameters
        ----------
        state       : State before action.
        action      : Action taken (0-based space index).
        reward      : Immediate reward received.
        next_state  : State after action.
        next_valid  : Valid actions in next_state (for max Q bootstrapping).
        done        : True if episode ended (then future Q = 0).

        Returns
        -------
        td_error : float — temporal difference error (useful for diagnostics).
        """
        current_q = self.q_table[state][action]

        # Bootstrap target
        if done or not next_valid:
            target = reward
        else:
            next_q_values = self.q_table[next_state]
            max_next_q = max(next_q_values[a] for a in next_valid)
            target = reward + self.discount_factor * max_next_q

        # TD error
        td_error = target - current_q

        # Update rule
        self.q_table[state][action] += self.learning_rate * td_error

        return td_error

    # ------------------------------------------------------------------
    # Epsilon Decay
    # ------------------------------------------------------------------

    def decay_epsilon(self) -> float:
        """Decay epsilon by the configured factor (call once per episode).

        Returns
        -------
        New epsilon value.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    # ------------------------------------------------------------------
    # Q-Table Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Serialise the agent's Q-table and hyperparameters to disk.

        Parameters
        ----------
        path : File path (e.g. 'models/q_table.pkl').
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "q_table":        dict(self.q_table),
            "num_actions":    self.num_actions,
            "learning_rate":  self.learning_rate,
            "discount_factor": self.discount_factor,
            "epsilon":        self.epsilon,
            "epsilon_min":    self.epsilon_min,
            "epsilon_decay":  self.epsilon_decay,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        print(f"[Agent] Q-table saved -> {path}  "
              f"({len(self.q_table)} states visited)")

    def load(self, path: str) -> None:
        """Load a previously saved Q-table from disk.

        Parameters
        ----------
        path : File path to the saved pickle file.
        """
        with open(path, "rb") as f:
            payload = pickle.load(f)

        loaded = defaultdict(lambda: np.zeros(self.num_actions, dtype=np.float64))
        for k, v in payload["q_table"].items():
            loaded[k] = np.array(v, dtype=np.float64)

        self.q_table        = loaded
        self.num_actions    = payload["num_actions"]
        self.learning_rate  = payload["learning_rate"]
        self.discount_factor = payload["discount_factor"]
        self.epsilon        = payload["epsilon"]
        self.epsilon_min    = payload["epsilon_min"]
        self.epsilon_decay  = payload["epsilon_decay"]
        print(f"[Agent] Q-table loaded <- {path}  "
              f"({len(self.q_table)} states)")

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_q_table_stats(self) -> dict:
        """Return summary statistics about the current Q-table."""
        all_values = np.concatenate(list(self.q_table.values()))
        return {
            "num_states_visited": len(self.q_table),
            "q_mean":  float(np.mean(all_values)),
            "q_std":   float(np.std(all_values)),
            "q_min":   float(np.min(all_values)),
            "q_max":   float(np.max(all_values)),
            "epsilon": round(self.epsilon, 4),
        }

    def __repr__(self) -> str:
        return (f"QLearningAgent(actions={self.num_actions}, "
                f"ε={self.epsilon:.3f}, "
                f"states={len(self.q_table)})")
