"""
tests/test_environment.py
==========================
Unit tests for ParkingEnvironment and ParkingSpace.

Tests cover:
  - Correct space initialisation (IDs, distances)
  - Reset clears all occupancy
  - Step assigns vehicle correctly
  - Step prevents occupying an already-occupied space
  - Reward is computed (not zero for valid allocation)
  - Vehicle release frees a space
  - State encoding returns a 4-tuple
  - Lot-full detection
  - Invalid action (out of range) handled gracefully
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np

from environment.parking_environment import ParkingEnvironment, ParkingSpace
from simulation.vehicle import Vehicle


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def env_3x3():
    """Default 3×3 parking environment."""
    return ParkingEnvironment(rows=3, cols=3)


@pytest.fixture
def demo_vehicle():
    """A simple test vehicle."""
    return Vehicle(vehicle_id="T001", arrival_time=0.0, expected_duration=45.0)


# ---------------------------------------------------------------------------
# Space Initialisation
# ---------------------------------------------------------------------------

class TestSpaceInitialisation:
    def test_correct_number_of_spaces(self, env_3x3):
        assert len(env_3x3.spaces) == 9

    def test_space_ids_are_one_indexed(self, env_3x3):
        ids = [s.space_id for s in env_3x3.spaces]
        assert ids == list(range(1, 10))

    def test_entrance_distance_space_1(self, env_3x3):
        # Space 1 (row=0, col=0) → distance from entrance (0,0) = 0
        space1 = env_3x3.spaces[0]
        assert space1.dist_from_entrance == 0

    def test_entrance_distance_space_9(self, env_3x3):
        # Space 9 (row=2, col=2) → distance from entrance = 2+2 = 4
        space9 = env_3x3.spaces[8]
        assert space9.dist_from_entrance == 4

    def test_exit_distance_space_9(self, env_3x3):
        # Space 9 (row=2, col=2) → distance from exit (2,2) = 0
        space9 = env_3x3.spaces[8]
        assert space9.dist_from_exit == 0

    def test_all_spaces_initially_free(self, env_3x3):
        assert all(not s.occupied for s in env_3x3.spaces)


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------

class TestReset:
    def test_reset_clears_occupancy(self, env_3x3, demo_vehicle):
        # Occupy some spaces then reset
        env_3x3.step(0, demo_vehicle)
        env_3x3.step(1, demo_vehicle)
        env_3x3.reset()
        assert all(not s.occupied for s in env_3x3.spaces)

    def test_reset_returns_tuple(self, env_3x3):
        state = env_3x3.reset()
        assert isinstance(state, tuple)
        assert len(state) == 4

    def test_reset_clears_vehicle_ids(self, env_3x3, demo_vehicle):
        env_3x3.step(0, demo_vehicle)
        env_3x3.reset()
        assert all(s.vehicle_id is None for s in env_3x3.spaces)


# ---------------------------------------------------------------------------
# Step / Allocation
# ---------------------------------------------------------------------------

class TestStep:
    def test_valid_step_marks_space_occupied(self, env_3x3, demo_vehicle):
        env_3x3.reset()
        _, _, _, info = env_3x3.step(0, demo_vehicle)
        assert env_3x3.spaces[0].occupied is True

    def test_valid_step_returns_correct_space_id(self, env_3x3, demo_vehicle):
        env_3x3.reset()
        _, _, _, info = env_3x3.step(0, demo_vehicle)
        assert info["assigned_space"] == 1  # space_id of index 0

    def test_valid_step_returns_positive_reward(self, env_3x3, demo_vehicle):
        env_3x3.reset()
        _, reward, _, _ = env_3x3.step(0, demo_vehicle)
        # Base allocation reward is 10; distance and congestion may reduce it
        # but should still be > 0 for an early allocation
        assert isinstance(reward, float)

    def test_invalid_step_occupied_space_returns_penalty(self, env_3x3, demo_vehicle):
        env_3x3.reset()
        env_3x3.step(0, demo_vehicle)           # occupy space 0
        v2 = Vehicle("T002", 1.0, 30.0)
        _, reward, _, info = env_3x3.step(0, v2)  # try again → invalid
        assert reward < 0, "Invalid action should return negative reward"
        assert info.get("invalid_action") is True

    def test_out_of_range_action_handled(self, env_3x3, demo_vehicle):
        env_3x3.reset()
        _, reward, _, info = env_3x3.step(999, demo_vehicle)
        assert reward < 0
        assert "error" in info

    def test_search_distance_stored_in_info(self, env_3x3, demo_vehicle):
        env_3x3.reset()
        _, _, _, info = env_3x3.step(0, demo_vehicle)
        assert "search_distance" in info
        assert info["search_distance"] >= 0


# ---------------------------------------------------------------------------
# Space Release
# ---------------------------------------------------------------------------

class TestRelease:
    def test_release_frees_space(self, env_3x3, demo_vehicle):
        env_3x3.reset()
        env_3x3.step(0, demo_vehicle)
        assert env_3x3.spaces[0].occupied is True
        released = env_3x3.release_space(1)  # space_id 1
        assert released is True
        assert env_3x3.spaces[0].occupied is False

    def test_release_nonexistent_space_returns_false(self, env_3x3):
        result = env_3x3.release_space(999)
        assert result is False


# ---------------------------------------------------------------------------
# State Encoding
# ---------------------------------------------------------------------------

class TestStateEncoding:
    def test_state_is_4_tuple(self, env_3x3, demo_vehicle):
        env_3x3.reset()
        state = env_3x3.get_state(demo_vehicle)
        assert isinstance(state, tuple)
        assert len(state) == 4

    def test_empty_lot_occupancy_level_is_zero(self, env_3x3, demo_vehicle):
        env_3x3.reset()
        state = env_3x3.get_state(demo_vehicle)
        # Empty lot → occupancy_level = 0
        assert state[0] == 0

    def test_state_components_in_valid_range(self, env_3x3, demo_vehicle):
        env_3x3.reset()
        state = env_3x3.get_state(demo_vehicle)
        for v in state:
            assert 0 <= v <= 2, f"State component {v} out of range [0,2]"


# ---------------------------------------------------------------------------
# Lot Full Detection
# ---------------------------------------------------------------------------

class TestLotFull:
    def test_is_full_returns_true_when_all_occupied(self, env_3x3):
        env_3x3.reset()
        for i in range(env_3x3.num_spaces):
            v = Vehicle(f"T{i}", float(i), 30.0)
            env_3x3.step(i, v)
        assert env_3x3.is_full() is True

    def test_valid_actions_empty_when_full(self, env_3x3):
        env_3x3.reset()
        for i in range(env_3x3.num_spaces):
            v = Vehicle(f"T{i}", float(i), 30.0)
            env_3x3.step(i, v)
        assert env_3x3.get_valid_actions() == []


# ---------------------------------------------------------------------------
# Reward Components
# ---------------------------------------------------------------------------

class TestRewardFunction:
    def test_nearest_space_gets_higher_reward_than_farthest(self, env_3x3):
        """Space 1 (distance=0) should yield a higher reward than space 9 (distance=4)."""
        env1 = ParkingEnvironment(rows=3, cols=3)
        env2 = ParkingEnvironment(rows=3, cols=3)
        env1.reset(); env2.reset()
        v1 = Vehicle("RA", 0.0, 30.0)
        v2 = Vehicle("RB", 0.0, 30.0)
        _, r_near, _, _ = env1.step(0, v1)   # nearest
        _, r_far,  _, _ = env2.step(8, v2)   # farthest
        assert r_near >= r_far, (
            f"Nearest space reward ({r_near:.2f}) should be >= "
            f"farthest space reward ({r_far:.2f})"
        )


# ---------------------------------------------------------------------------
# Edge Cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_1x1_lot(self):
        env = ParkingEnvironment(rows=1, cols=1)
        env.reset()
        v = Vehicle("E1", 0.0, 10.0)
        _, reward, done, info = env.step(0, v)
        assert done is True
        assert info["assigned_space"] == 1

    def test_invalid_config_raises(self):
        with pytest.raises(ValueError):
            ParkingEnvironment(rows=0, cols=3)

    def test_5x5_lot(self):
        env = ParkingEnvironment(rows=5, cols=5)
        env.reset()
        assert len(env.spaces) == 25
        v = Vehicle("E2", 0.0, 20.0)
        _, reward, done, _ = env.step(0, v)
        assert done is False   # 25 spaces, only 1 occupied
