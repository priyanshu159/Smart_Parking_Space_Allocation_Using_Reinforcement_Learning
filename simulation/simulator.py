"""
simulation/simulator.py
========================
Parking lot simulator for the Smart Parking RL project.

This module generates vehicles and runs episodes for both the RL agent
and the traditional baseline strategies.

Vehicle Arrival Model
---------------------
  Vehicles arrive according to a Poisson process with rate ARRIVAL_RATE.
  Inter-arrival times are exponentially distributed.

Parking Duration Model
----------------------
  Each vehicle's expected duration is sampled from one of three classes
  (short / medium / long) according to DURATION_CLASS_PROBS, then a
  uniform value is drawn within that class's range.

Episode Structure
-----------------
  1. Reset environment.
  2. Optionally pre-occupy some spaces (varied starting conditions).
  3. Generate N vehicles.
  4. For each vehicle:
       a. Check if lot is full → skip with penalty.
       b. Ask strategy for action.
       c. Environment executes step().
       d. If RL agent, update Q-table.
       e. Record metrics.
  5. Return episode metrics dict.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Dict, List, Optional, Tuple, Any

import numpy as np

import config
from simulation.vehicle import Vehicle
from environment.parking_environment import ParkingEnvironment


# ---------------------------------------------------------------------------
# Vehicle Generator
# ---------------------------------------------------------------------------

def generate_vehicles(
    n: int,
    rng: np.random.RandomState,
    arrival_rate: float = config.ARRIVAL_RATE,
) -> List[Vehicle]:
    """Generate a list of *n* vehicles with randomised attributes.

    Parameters
    ----------
    n             : Number of vehicles to generate.
    rng           : NumPy RandomState for reproducibility.
    arrival_rate  : Poisson arrival rate (vehicles per time unit).

    Returns
    -------
    List[Vehicle] ordered by arrival time.
    """
    vehicles: List[Vehicle] = []
    current_time = 0.0

    duration_classes = list(config.DURATION_CLASS_PROBS.keys())
    duration_probs   = [config.DURATION_CLASS_PROBS[c] for c in duration_classes]

    for i in range(n):
        # Poisson arrivals → exponential inter-arrival times
        inter_arrival = rng.exponential(1.0 / arrival_rate)
        current_time += inter_arrival

        # Sample duration class, then draw duration within its range
        chosen_class = rng.choice(duration_classes, p=duration_probs)
        low, high = config.DURATION_RANGES[chosen_class]
        duration = float(rng.uniform(low, high))

        vehicles.append(Vehicle(
            vehicle_id=f"V{i+1:04d}",
            arrival_time=round(current_time, 2),
            expected_duration=round(duration, 1),
        ))

    return vehicles


# ---------------------------------------------------------------------------
# Episode Metrics Helper
# ---------------------------------------------------------------------------

def _empty_metrics() -> Dict[str, Any]:
    return {
        "total_reward":        0.0,
        "avg_search_distance": 0.0,
        "avg_congestion":      0.0,
        "space_utilisation":   0.0,
        "num_allocations":     0,
        "num_invalid":         0,
        "vehicles":            [],
    }


# ---------------------------------------------------------------------------
# ParkingSimulator
# ---------------------------------------------------------------------------

class ParkingSimulator:
    """Runs parking episodes for both RL and traditional strategies.

    Parameters
    ----------
    env : ParkingEnvironment
        The shared environment instance.
    num_vehicles : int
        Number of vehicles per episode.
    pre_occupy_fraction : float
        Fraction of spaces pre-occupied at episode start (adds variety).
    """

    def __init__(
        self,
        env: ParkingEnvironment,
        num_vehicles: int = config.NUM_VEHICLES_PER_EPISODE,
        pre_occupy_fraction: float = 0.0,
    ):
        self.env = env
        self.num_vehicles = num_vehicles
        self.pre_occupy_fraction = pre_occupy_fraction

    # ------------------------------------------------------------------
    # RL Agent Episode
    # ------------------------------------------------------------------

    def run_rl_episode(
        self,
        agent,
        seed: Optional[int] = None,
        train: bool = True,
    ) -> Dict[str, Any]:
        """Run one episode with the Q-Learning agent.

        Parameters
        ----------
        agent  : QLearningAgent instance.
        seed   : Random seed for this episode.
        train  : If True, updates agent Q-table; if False, greedy inference.

        Returns
        -------
        metrics : dict with episode statistics.
        """
        rng = np.random.RandomState(seed)

        # Reset environment
        self.env.reset(seed=seed)
        if self.pre_occupy_fraction > 0:
            self.env.pre_occupy(self.pre_occupy_fraction, rng)

        # Generate vehicles
        vehicles = generate_vehicles(self.num_vehicles, rng)

        metrics = _empty_metrics()
        total_reward = 0.0
        vehicle_records = []

        for vehicle in vehicles:
            if self.env.is_full():
                metrics["num_invalid"] += 1
                continue

            # Get current state
            state = self.env.get_state(vehicle)
            valid_actions = self.env.get_valid_actions()

            if not valid_actions:
                metrics["num_invalid"] += 1
                continue

            # Agent selects action (epsilon-greedy during training, greedy otherwise)
            action = agent.select_action(state, valid_actions, greedy=not train)

            # Environment step
            next_state, reward, done, info = self.env.step(action, vehicle)

            # Q-table update (only during training)
            if train:
                next_valid = self.env.get_valid_actions()
                agent.update(state, action, reward, next_state, next_valid, done)

            # Record
            total_reward += reward
            vehicle.assigned_space = info.get("assigned_space")
            vehicle.search_distance = info.get("search_distance")
            vehicle.reward_received = reward
            vehicle.actual_entry_time = vehicle.arrival_time
            vehicle.actual_exit_time = vehicle.arrival_time + vehicle.expected_duration
            vehicle_records.append(vehicle)
            metrics["num_allocations"] += 1

        # Decay exploration after each episode
        if train:
            agent.decay_epsilon()

        # Aggregate metrics
        env_metrics = self.env.get_episode_metrics()
        metrics["total_reward"]        = total_reward
        metrics["avg_search_distance"] = env_metrics["avg_search_distance"]
        metrics["avg_congestion"]      = env_metrics["avg_congestion"]
        metrics["space_utilisation"]   = env_metrics["utilisation"]
        metrics["vehicles"]            = vehicle_records

        return metrics

    # ------------------------------------------------------------------
    # Traditional Baseline Episode
    # ------------------------------------------------------------------

    def run_traditional_episode(
        self,
        strategy,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run one episode with a traditional (non-RL) strategy.

        Parameters
        ----------
        strategy : An object with .select_action(env, vehicle) → action_index.
        seed     : Random seed for this episode.

        Returns
        -------
        metrics : dict with episode statistics.
        """
        rng = np.random.RandomState(seed)

        # Reset environment
        self.env.reset(seed=seed)
        if self.pre_occupy_fraction > 0:
            self.env.pre_occupy(self.pre_occupy_fraction, rng)

        # Same vehicles as RL episode (same seed → same sequence)
        vehicles = generate_vehicles(self.num_vehicles, rng)

        metrics = _empty_metrics()
        vehicle_records = []

        for vehicle in vehicles:
            if self.env.is_full():
                metrics["num_invalid"] += 1
                continue

            valid_actions = self.env.get_valid_actions()
            if not valid_actions:
                metrics["num_invalid"] += 1
                continue

            # Traditional strategy selects action
            action = strategy.select_action(self.env, vehicle)

            # Environment step
            _next_state, reward, _done, info = self.env.step(action, vehicle)

            vehicle.assigned_space = info.get("assigned_space")
            vehicle.search_distance = info.get("search_distance")
            vehicle.reward_received = reward
            vehicle.actual_entry_time = vehicle.arrival_time
            vehicle.actual_exit_time = vehicle.arrival_time + vehicle.expected_duration
            vehicle_records.append(vehicle)
            metrics["num_allocations"] += 1

        env_metrics = self.env.get_episode_metrics()
        metrics["avg_search_distance"] = env_metrics["avg_search_distance"]
        metrics["avg_congestion"]      = env_metrics["avg_congestion"]
        metrics["space_utilisation"]   = env_metrics["utilisation"]
        metrics["vehicles"]            = vehicle_records

        return metrics

    # ------------------------------------------------------------------
    # Multi-Episode Evaluation (multiple seeds)
    # ------------------------------------------------------------------

    def evaluate_over_seeds(
        self,
        strategy_or_agent,
        seeds: List[int],
        is_rl: bool = True,
    ) -> Dict[str, Any]:
        """Run the strategy across multiple seeds and aggregate results.

        Returns
        -------
        dict with mean and std for each metric.
        """
        results: Dict[str, List[float]] = {
            "avg_search_distance": [],
            "avg_congestion":      [],
            "space_utilisation":   [],
            "num_allocations":     [],
        }

        for seed in seeds:
            if is_rl:
                ep = self.run_rl_episode(strategy_or_agent, seed=seed, train=False)
            else:
                ep = self.run_traditional_episode(strategy_or_agent, seed=seed)

            results["avg_search_distance"].append(ep["avg_search_distance"])
            results["avg_congestion"].append(ep["avg_congestion"])
            results["space_utilisation"].append(ep["space_utilisation"])
            results["num_allocations"].append(ep["num_allocations"])

        aggregated: Dict[str, Any] = {}
        for key, vals in results.items():
            aggregated[f"{key}_mean"] = float(np.mean(vals))
            aggregated[f"{key}_std"]  = float(np.std(vals))
        return aggregated
