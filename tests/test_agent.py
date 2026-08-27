"""
tests/test_agent.py
====================
Unit tests for the QLearningAgent.

Tests cover:
  - Q-table initialises with zeros for unseen states
  - Action selection returns a valid action
  - Epsilon-greedy explores when epsilon=1
  - Epsilon-greedy exploits when epsilon=0
  - Q-value update follows the correct formula
  - Epsilon decay reduces epsilon
  - Epsilon never goes below epsilon_min
  - Save and load preserves Q-table
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tempfile
import numpy as np
import pytest

from agent.q_learning_agent import QLearningAgent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def agent():
    """A fresh Q-Learning agent with 9 actions (3×3 lot)."""
    return QLearningAgent(
        num_actions=9,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.99,
    )


@pytest.fixture
def greedy_agent():
    """Agent with epsilon=0 (pure exploitation)."""
    return QLearningAgent(
        num_actions=9,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=0.0,
        epsilon_min=0.0,
        epsilon_decay=1.0,
    )


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

class TestInitialisation:
    def test_q_table_starts_empty(self, agent):
        assert len(agent.q_table) == 0

    def test_unseen_state_returns_zeros(self, agent):
        state = (0, 0, 0, 0)
        q_vals = agent.q_table[state]
        assert np.all(q_vals == 0.0)
        assert len(q_vals) == 9

    def test_invalid_num_actions_raises(self):
        with pytest.raises(ValueError):
            QLearningAgent(num_actions=0)


# ---------------------------------------------------------------------------
# Action Selection
# ---------------------------------------------------------------------------

class TestActionSelection:
    def test_selected_action_is_in_valid_actions(self, agent):
        state = (0, 0, 1, 0)
        valid = [0, 2, 4, 6, 8]
        action = agent.select_action(state, valid)
        assert action in valid

    def test_no_valid_actions_raises(self, agent):
        with pytest.raises(ValueError):
            agent.select_action((0, 0, 0, 0), [])

    def test_explore_when_epsilon_one(self, agent):
        """With epsilon=1, the agent should explore (random from valid)."""
        agent.epsilon = 1.0
        state = (0, 0, 0, 0)
        valid = [1, 3, 5]
        actions = [agent.select_action(state, valid) for _ in range(100)]
        # All selected actions must be from valid list
        assert all(a in valid for a in actions)

    def test_exploit_when_epsilon_zero(self, greedy_agent):
        """With epsilon=0, the agent always picks the highest Q-value action."""
        state = (1, 0, 1, 0)
        # Manually set Q-values so action 5 is clearly best
        greedy_agent.q_table[state] = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 99.0, 0.0, 0.0, 0.0]
        )
        valid = list(range(9))
        action = greedy_agent.select_action(state, valid, greedy=True)
        assert action == 5

    def test_exploit_only_valid_actions(self, greedy_agent):
        """Agent must not pick an invalid (occupied) action even if it has high Q."""
        state = (0, 0, 0, 0)
        greedy_agent.q_table[state][3] = 100.0   # very high, but action 3 is invalid
        valid = [0, 1, 2, 4]
        action = greedy_agent.select_action(state, valid, greedy=True)
        assert action in valid


# ---------------------------------------------------------------------------
# Q-Value Update
# ---------------------------------------------------------------------------

class TestQUpdate:
    def test_q_value_increases_for_positive_reward(self, agent):
        """Positive reward should increase Q(s,a)."""
        state  = (0, 0, 0, 0)
        action = 2
        nstate = (1, 0, 0, 0)
        initial_q = agent.q_table[state][action]

        agent.update(state, action, reward=10.0,
                     next_state=nstate, next_valid=[0, 1], done=False)

        assert agent.q_table[state][action] > initial_q

    def test_q_value_decreases_for_negative_reward(self, agent):
        """Negative reward should decrease Q(s,a)."""
        state  = (2, 2, 2, 2)
        action = 7
        nstate = (2, 2, 2, 2)
        initial_q = agent.q_table[state][action]

        agent.update(state, action, reward=-20.0,
                     next_state=nstate, next_valid=[1, 3], done=False)

        assert agent.q_table[state][action] < initial_q

    def test_done_uses_zero_future_value(self, agent):
        """When done=True, future reward = 0 → target = reward."""
        state  = (0, 0, 0, 0)
        action = 0
        alpha  = agent.learning_rate
        reward = 5.0

        initial_q = float(agent.q_table[state][action])
        agent.update(state, action, reward=reward,
                     next_state=(1, 0, 0, 0), next_valid=[], done=True)

        expected_q = initial_q + alpha * (reward - initial_q)
        assert abs(agent.q_table[state][action] - expected_q) < 1e-9

    def test_q_update_formula_correctness(self, agent):
        """Verify the exact Q-learning formula is applied."""
        s  = (0, 1, 0, 0)
        a  = 4
        ns = (1, 1, 0, 0)
        r  = 8.0
        alpha = agent.learning_rate
        gamma = agent.discount_factor

        # Set known Q-values
        agent.q_table[s][a]   = 2.0
        agent.q_table[ns][0]  = 5.0
        agent.q_table[ns][1]  = 3.0

        valid_next = [0, 1]
        agent.update(s, a, reward=r, next_state=ns, next_valid=valid_next, done=False)

        max_next_q = 5.0   # max of ns valid actions
        target     = r + gamma * max_next_q          # 8 + 0.95*5 = 12.75
        expected_q = 2.0 + alpha * (target - 2.0)   # 2 + 0.1*(12.75-2) = 3.075
        assert abs(agent.q_table[s][a] - expected_q) < 1e-9


# ---------------------------------------------------------------------------
# Epsilon Decay
# ---------------------------------------------------------------------------

class TestEpsilonDecay:
    def test_epsilon_decreases_after_decay(self, agent):
        initial_eps = agent.epsilon
        agent.decay_epsilon()
        assert agent.epsilon < initial_eps

    def test_epsilon_never_below_min(self):
        a = QLearningAgent(num_actions=9, epsilon=0.051, epsilon_min=0.05,
                           epsilon_decay=0.99)
        for _ in range(1000):
            a.decay_epsilon()
        assert a.epsilon >= a.epsilon_min

    def test_epsilon_decay_formula(self, agent):
        initial = agent.epsilon
        decay   = agent.epsilon_decay
        agent.decay_epsilon()
        expected = max(agent.epsilon_min, initial * decay)
        assert abs(agent.epsilon - expected) < 1e-9


# ---------------------------------------------------------------------------
# Save / Load
# ---------------------------------------------------------------------------

class TestSaveLoad:
    def test_save_and_load_preserves_q_values(self, agent):
        state  = (0, 1, 2, 0)
        action = 3
        agent.q_table[state][action] = 42.0

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test_q.pkl")
            agent.save(path)

            # Create fresh agent and load
            agent2 = QLearningAgent(num_actions=9)
            agent2.load(path)

            assert abs(agent2.q_table[state][action] - 42.0) < 1e-9

    def test_load_nonexistent_raises(self, agent):
        with pytest.raises(FileNotFoundError):
            agent.load("/nonexistent/path/q.pkl")
