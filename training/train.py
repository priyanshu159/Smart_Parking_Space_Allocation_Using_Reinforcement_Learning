"""
training/train.py
==================
Training pipeline for the Q-Learning agent.

Training Loop (per episode):
  1. Reset environment (optionally pre-occupy some spaces for variety).
  2. Generate vehicles for this episode.
  3. For each vehicle:
       a. Encode state.
       b. Agent selects action (epsilon-greedy).
       c. Environment executes step → reward, next_state.
       d. Agent updates Q-table.
  4. Decay epsilon.
  5. Record episode metrics.

All metrics are tracked across episodes so that learning can be verified
by inspecting the reward curve and other plots.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

import config
from environment.parking_environment import ParkingEnvironment
from agent.q_learning_agent import QLearningAgent
from simulation.simulator import ParkingSimulator


# ---------------------------------------------------------------------------
# TrainingHistory
# ---------------------------------------------------------------------------

@dataclass
class TrainingHistory:
    """Container for all per-episode training metrics.

    Attributes
    ----------
    episode_rewards      : Total reward per episode.
    avg_search_distances : Average search distance per episode.
    avg_congestion       : Average congestion per episode.
    space_utilisation    : Lot utilisation at end of episode.
    epsilon_values       : Epsilon value at end of each episode.
    num_allocations      : Successful allocations per episode.
    num_invalid          : Invalid allocation attempts per episode.
    """
    episode_rewards:      List[float] = field(default_factory=list)
    avg_search_distances: List[float] = field(default_factory=list)
    avg_congestion:       List[float] = field(default_factory=list)
    space_utilisation:    List[float] = field(default_factory=list)
    epsilon_values:       List[float] = field(default_factory=list)
    num_allocations:      List[int]   = field(default_factory=list)
    num_invalid:          List[int]   = field(default_factory=list)

    def moving_average(self, window: int = 50) -> List[float]:
        """Compute moving average of episode rewards for smooth trend lines."""
        rewards = np.array(self.episode_rewards)
        if len(rewards) < window:
            return list(rewards)
        return list(np.convolve(rewards, np.ones(window)/window, mode="valid"))

    def summary(self) -> dict:
        """Return summary statistics over all training episodes."""
        rewards = np.array(self.episode_rewards)
        dists   = np.array(self.avg_search_distances)
        return {
            "total_episodes":           len(rewards),
            "final_epsilon":            round(self.epsilon_values[-1], 4) if self.epsilon_values else None,
            "avg_reward_last_100":      float(np.mean(rewards[-100:])) if len(rewards) >= 100 else float(np.mean(rewards)),
            "avg_search_dist_last_100": float(np.mean(dists[-100:]))   if len(dists)   >= 100 else float(np.mean(dists)),
            "best_episode_reward":      float(np.max(rewards)) if len(rewards) else 0.0,
        }


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """Manages the Q-Learning training loop.

    Parameters
    ----------
    env              : ParkingEnvironment instance.
    agent            : QLearningAgent instance.
    simulator        : ParkingSimulator instance.
    num_episodes     : How many episodes to train for.
    save_path        : Where to save the trained Q-table.
    verbose          : Print progress every N episodes (0 = silent).
    pre_occupy_frac  : Fraction of spaces pre-occupied at episode start.
    """

    def __init__(
        self,
        env:             ParkingEnvironment,
        agent:           QLearningAgent,
        simulator:       ParkingSimulator,
        num_episodes:    int  = config.NUM_EPISODES,
        save_path:       str  = os.path.join(config.MODELS_DIR, "q_table.pkl"),
        verbose:         int  = 100,
        pre_occupy_frac: float = 0.2,
    ):
        self.env            = env
        self.agent          = agent
        self.simulator      = simulator
        self.num_episodes   = num_episodes
        self.save_path      = save_path
        self.verbose        = verbose
        self.pre_occupy_frac = pre_occupy_frac

        # Store pre-occupy fraction on simulator
        self.simulator.pre_occupy_fraction = pre_occupy_frac

    def train(self, seed: Optional[int] = config.RANDOM_SEED) -> TrainingHistory:
        """Execute the full training loop.

        Parameters
        ----------
        seed : Base random seed.  Each episode uses seed + episode_number
               for variety while maintaining reproducibility.

        Returns
        -------
        history : TrainingHistory with all recorded metrics.
        """
        history = TrainingHistory()
        start_time = time.time()

        print(f"\n{'='*60}")
        print(f"  Q-Learning Training")
        print(f"  Episodes : {self.num_episodes}")
        print(f"  Lot size : {self.env.rows}x{self.env.cols} = {self.env.num_spaces} spaces")
        print(f"  Vehicles : {self.simulator.num_vehicles} per episode")
        print(f"  alpha={self.agent.learning_rate}  gamma={self.agent.discount_factor}  "
              f"eps={self.agent.epsilon}->{self.agent.epsilon_min}  decay={self.agent.epsilon_decay}")
        print(f"{'='*60}\n")

        for episode in range(self.num_episodes):
            # Each episode gets a unique but deterministic seed
            ep_seed = (seed + episode) if seed is not None else None

            # Run one training episode
            metrics = self.simulator.run_rl_episode(
                self.agent, seed=ep_seed, train=True
            )

            # Record metrics
            history.episode_rewards.append(metrics["total_reward"])
            history.avg_search_distances.append(metrics["avg_search_distance"])
            history.avg_congestion.append(metrics["avg_congestion"])
            history.space_utilisation.append(metrics["space_utilisation"])
            history.epsilon_values.append(self.agent.epsilon)
            history.num_allocations.append(metrics["num_allocations"])
            history.num_invalid.append(metrics["num_invalid"])

            # Progress logging
            if self.verbose > 0 and (episode + 1) % self.verbose == 0:
                recent_rewards = history.episode_rewards[-self.verbose:]
                avg_reward     = np.mean(recent_rewards)
                avg_dist       = np.mean(history.avg_search_distances[-self.verbose:])
                elapsed        = time.time() - start_time

                print(f"  Ep {episode+1:5d}/{self.num_episodes}  |  "
                      f"Avg Reward: {avg_reward:7.2f}  |  "
                      f"Avg Dist: {avg_dist:.2f}  |  "
                      f"eps: {self.agent.epsilon:.4f}  |  "
                      f"States: {len(self.agent.q_table):4d}  |  "
                      f"Time: {elapsed:.1f}s")

        # Save trained Q-table
        self.agent.save(self.save_path)

        elapsed = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"  Training complete in {elapsed:.1f}s")
        summary = history.summary()
        for k, v in summary.items():
            print(f"    {k}: {v}")
        print(f"{'='*60}\n")

        return history
