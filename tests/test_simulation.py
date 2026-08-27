"""
tests/test_simulation.py
=========================
Unit tests for the vehicle simulation and simulator.

Tests cover:
  - Vehicle generation produces correct number of vehicles
  - Vehicles are ordered by arrival time
  - Duration classes are correctly assigned
  - Simulator runs a full RL episode without error
  - Simulator runs a full traditional episode without error
  - Episode metrics have expected keys
  - All-full lot is handled gracefully (no crash)
  - Zero vehicles edge case
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from simulation.vehicle import Vehicle, classify_duration
from simulation.simulator import ParkingSimulator, generate_vehicles
from environment.parking_environment import ParkingEnvironment
from agent.q_learning_agent import QLearningAgent
from baselines.traditional_parking import NearestAvailableStrategy


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def env():
    return ParkingEnvironment(rows=3, cols=3)


@pytest.fixture
def agent(env):
    return QLearningAgent(num_actions=env.num_spaces)


@pytest.fixture
def simulator(env):
    return ParkingSimulator(env, num_vehicles=15)


@pytest.fixture
def traditional():
    return NearestAvailableStrategy()


# ---------------------------------------------------------------------------
# Vehicle Generation
# ---------------------------------------------------------------------------

class TestVehicleGeneration:
    def test_correct_number_of_vehicles(self):
        rng = np.random.RandomState(42)
        vehicles = generate_vehicles(10, rng)
        assert len(vehicles) == 10

    def test_vehicles_ordered_by_arrival_time(self):
        rng = np.random.RandomState(42)
        vehicles = generate_vehicles(20, rng)
        times = [v.arrival_time for v in vehicles]
        assert times == sorted(times)

    def test_arrival_times_are_positive(self):
        rng = np.random.RandomState(42)
        vehicles = generate_vehicles(20, rng)
        assert all(v.arrival_time >= 0 for v in vehicles)

    def test_durations_are_positive(self):
        rng = np.random.RandomState(42)
        vehicles = generate_vehicles(20, rng)
        assert all(v.expected_duration > 0 for v in vehicles)

    def test_duration_classes_in_range(self):
        rng = np.random.RandomState(42)
        vehicles = generate_vehicles(50, rng)
        assert all(v.duration_class in {0, 1, 2} for v in vehicles)

    def test_zero_vehicles(self):
        rng = np.random.RandomState(42)
        vehicles = generate_vehicles(0, rng)
        assert vehicles == []

    def test_vehicle_ids_are_unique(self):
        rng = np.random.RandomState(42)
        vehicles = generate_vehicles(30, rng)
        ids = [v.vehicle_id for v in vehicles]
        assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# Vehicle Dataclass
# ---------------------------------------------------------------------------

class TestVehicle:
    def test_short_duration_class(self):
        v = Vehicle("A", 0.0, 15.0)
        assert v.duration_class == 0

    def test_medium_duration_class(self):
        v = Vehicle("B", 0.0, 60.0)
        assert v.duration_class == 1

    def test_long_duration_class(self):
        v = Vehicle("C", 0.0, 120.0)
        assert v.duration_class == 2

    def test_classify_duration_boundary_short(self):
        assert classify_duration(30) == 0

    def test_classify_duration_boundary_medium(self):
        assert classify_duration(31) == 1
        assert classify_duration(90) == 1

    def test_classify_duration_boundary_long(self):
        assert classify_duration(91) == 2

    def test_duration_label(self):
        v_short  = Vehicle("S", 0.0, 10.0)
        v_medium = Vehicle("M", 0.0, 60.0)
        v_long   = Vehicle("L", 0.0, 150.0)
        assert v_short.duration_label  == "short"
        assert v_medium.duration_label == "medium"
        assert v_long.duration_label   == "long"

    def test_actual_duration_computed(self):
        v = Vehicle("D", 0.0, 30.0)
        v.actual_entry_time = 5.0
        v.actual_exit_time  = 35.0
        assert v.actual_duration == 30.0

    def test_actual_duration_none_when_not_exited(self):
        v = Vehicle("E", 0.0, 30.0)
        assert v.actual_duration is None


# ---------------------------------------------------------------------------
# RL Episode
# ---------------------------------------------------------------------------

class TestRLEpisode:
    def test_rl_episode_completes_without_error(self, simulator, agent):
        metrics = simulator.run_rl_episode(agent, seed=42, train=True)
        assert isinstance(metrics, dict)

    def test_rl_episode_has_required_keys(self, simulator, agent):
        metrics = simulator.run_rl_episode(agent, seed=42, train=True)
        required = {"total_reward", "avg_search_distance", "avg_congestion",
                    "space_utilisation", "num_allocations", "num_invalid", "vehicles"}
        assert required.issubset(metrics.keys())

    def test_rl_episode_num_allocations_positive(self, simulator, agent):
        metrics = simulator.run_rl_episode(agent, seed=42, train=True)
        # With 15 vehicles and 9 spaces, some should be allocated
        assert metrics["num_allocations"] > 0

    def test_rl_episode_updates_q_table(self, simulator, agent):
        initial_states = len(agent.q_table)
        simulator.run_rl_episode(agent, seed=42, train=True)
        assert len(agent.q_table) >= initial_states   # Q-table may grow

    def test_rl_episode_decays_epsilon(self, simulator, agent):
        initial_eps = agent.epsilon
        simulator.run_rl_episode(agent, seed=42, train=True)
        assert agent.epsilon <= initial_eps


# ---------------------------------------------------------------------------
# Traditional Episode
# ---------------------------------------------------------------------------

class TestTraditionalEpisode:
    def test_traditional_episode_completes(self, simulator, traditional):
        metrics = simulator.run_traditional_episode(traditional, seed=42)
        assert isinstance(metrics, dict)

    def test_traditional_episode_has_required_keys(self, simulator, traditional):
        metrics = simulator.run_traditional_episode(traditional, seed=42)
        required = {"avg_search_distance", "avg_congestion",
                    "space_utilisation", "num_allocations"}
        assert required.issubset(metrics.keys())

    def test_traditional_allocations_positive(self, simulator, traditional):
        metrics = simulator.run_traditional_episode(traditional, seed=42)
        assert metrics["num_allocations"] > 0

    def test_traditional_search_distance_non_negative(self, simulator, traditional):
        metrics = simulator.run_traditional_episode(traditional, seed=42)
        assert metrics["avg_search_distance"] >= 0


# ---------------------------------------------------------------------------
# Multi-Seed Evaluation
# ---------------------------------------------------------------------------

class TestMultiSeedEval:
    def test_evaluate_over_seeds_returns_mean_std(self, simulator, traditional):
        seeds = [42, 123]
        result = simulator.evaluate_over_seeds(traditional, seeds, is_rl=False)
        assert "avg_search_distance_mean" in result
        assert "avg_search_distance_std"  in result

    def test_std_is_non_negative(self, simulator, traditional):
        result = simulator.evaluate_over_seeds(traditional, [42, 123, 456], is_rl=False)
        for key in result:
            if "_std" in key:
                assert result[key] >= 0


# ---------------------------------------------------------------------------
# Edge Cases
# ---------------------------------------------------------------------------

class TestSimulatorEdgeCases:
    def test_zero_vehicles_episode(self, env, agent):
        sim = ParkingSimulator(env, num_vehicles=0)
        metrics = sim.run_rl_episode(agent, seed=42, train=False)
        assert metrics["num_allocations"] == 0

    def test_more_vehicles_than_spaces(self, env, agent):
        """Should handle gracefully when vehicles > spaces (some won't be allocated)."""
        sim = ParkingSimulator(env, num_vehicles=30)  # more than 9 spaces
        metrics = sim.run_rl_episode(agent, seed=42, train=False)
        # Some vehicles will be turned away (invalid)
        assert metrics["num_allocations"] <= env.num_spaces
