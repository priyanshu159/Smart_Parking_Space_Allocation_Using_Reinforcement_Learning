"""
main.py
========
Command-line entry point for the Smart Parking RL project.

Usage
-----
  # Train the Q-Learning agent
  python main.py --mode train

  # Evaluate (RL vs Traditional) using saved model
  python main.py --mode evaluate

  # Run full pipeline: train + evaluate + compare + plot
  python main.py --mode all

  # Demo: allocate a single vehicle and show the lot
  python main.py --mode demo

Optional arguments
------------------
  --episodes    INT    Number of training episodes (default: from config.py)
  --rows        INT    Parking lot rows
  --cols        INT    Parking lot columns
  --vehicles    INT    Vehicles per episode
  --seed        INT    Random seed
  --model       PATH   Path to save/load Q-table (default: models/q_table.pkl)
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# Ensure project root is on PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from environment.parking_environment import ParkingEnvironment
from agent.q_learning_agent import QLearningAgent
from simulation.simulator import ParkingSimulator
from baselines.traditional_parking import NearestAvailableStrategy
from training.train import Trainer
from evaluation.evaluate import Evaluator
from visualization.plots import ParkingPlotter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_components(args: argparse.Namespace):
    """Construct the environment, agent, and simulator from CLI args."""
    env = ParkingEnvironment(rows=args.rows, cols=args.cols)
    agent = QLearningAgent(
        num_actions=env.num_spaces,
        learning_rate=args.lr,
        discount_factor=args.gamma,
        epsilon=args.epsilon,
        epsilon_min=config.EPSILON_MIN,
        epsilon_decay=args.epsilon_decay,
    )
    simulator = ParkingSimulator(env, num_vehicles=args.vehicles)
    return env, agent, simulator


def ensure_dirs():
    """Create output directories if they don't exist."""
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR,  exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Mode: train
# ---------------------------------------------------------------------------

def run_train(args: argparse.Namespace):
    """Train the Q-Learning agent and save plots."""
    print("\n[Mode: TRAIN]")
    ensure_dirs()
    np.random.seed(args.seed)

    env, agent, simulator = build_components(args)
    trainer = Trainer(
        env=env,
        agent=agent,
        simulator=simulator,
        num_episodes=args.episodes,
        save_path=args.model,
        verbose=max(1, args.episodes // 10),
        pre_occupy_frac=0.2,
    )

    history = trainer.train(seed=args.seed)

    # Generate training plots
    plotter = ParkingPlotter()
    print("\n[Plots] Generating training visualisations …")
    plotter.generate_all_training_plots(history)
    plotter.plot_parking_lot(env, title="Parking Lot — End of Training")
    print(f"\n[Plots] All plots saved to: {config.PLOTS_DIR}")

    return history


# ---------------------------------------------------------------------------
# Mode: evaluate
# ---------------------------------------------------------------------------

def run_evaluate(args: argparse.Namespace):
    """Load saved model and evaluate RL vs Traditional."""
    print("\n[Mode: EVALUATE]")
    ensure_dirs()

    env, agent, simulator = build_components(args)

    if not os.path.exists(args.model):
        print(f"[ERROR] No saved model found at '{args.model}'.")
        print("        Run:  python main.py --mode train  first.")
        sys.exit(1)

    agent.load(args.model)
    # Set epsilon to 0 for greedy evaluation
    agent.epsilon = 0.0

    evaluator = Evaluator(env, simulator, seeds=config.EVAL_SEEDS)
    rl_results   = evaluator.evaluate_rl(agent)
    trad_results = evaluator.evaluate_traditional(NearestAvailableStrategy())

    comparison = evaluator.compare(rl_results, trad_results)

    # Plot comparison
    plotter = ParkingPlotter()
    plotter.plot_comparison(rl_results, trad_results)
    print(f"\n[Plots] Comparison chart saved to: {config.PLOTS_DIR}")

    return rl_results, trad_results, comparison


# ---------------------------------------------------------------------------
# Mode: all (train + evaluate)
# ---------------------------------------------------------------------------

def run_all(args: argparse.Namespace):
    """Full pipeline: train → save → evaluate → compare → plot everything."""
    print("\n[Mode: ALL — Full Pipeline]")
    history = run_train(args)
    rl_results, trad_results, comparison = run_evaluate(args)
    return history, rl_results, trad_results, comparison


# ---------------------------------------------------------------------------
# Mode: demo
# ---------------------------------------------------------------------------

def run_demo(args: argparse.Namespace):
    """Interactive demo: show lot, assign one vehicle, print result."""
    print("\n[Mode: DEMO]")
    ensure_dirs()

    env, agent, simulator = build_components(args)

    # Load model if available, otherwise use untrained agent
    if os.path.exists(args.model):
        agent.load(args.model)
        agent.epsilon = 0.0
        print("[Demo] Using trained Q-Learning agent.")
    else:
        print("[Demo] No saved model found — using untrained agent (random actions).")

    # Reset environment and pre-occupy ~30% of spaces for a realistic demo
    env.reset(seed=args.seed)
    rng = np.random.RandomState(args.seed)
    env.pre_occupy(0.33, rng)

    print(env.render())

    # Create a demo vehicle
    from simulation.vehicle import Vehicle
    demo_vehicle = Vehicle(
        vehicle_id="DEMO",
        arrival_time=0.0,
        expected_duration=45.0,
    )
    print(f"\n[Demo] Incoming vehicle: {demo_vehicle}")

    state = env.get_state(demo_vehicle)
    valid = env.get_valid_actions()

    if not valid:
        print("[Demo] Parking lot is full — no space available.")
        return

    action = agent.select_action(state, valid, greedy=True)
    next_state, reward, done, info = env.step(action, demo_vehicle)

    assigned = info.get("assigned_space")
    dist     = info.get("search_distance")
    print(f"\n[Demo] RL assigned: Space {assigned}  |  "
          f"Search distance: {dist}  |  Reward: {reward:.2f}")
    print(env.render(highlight_space_id=assigned))

    # Save a snapshot of the lot
    plotter = ParkingPlotter()
    plotter.plot_parking_lot(env, highlight_space_id=assigned,
                             title="Demo — RL Parking Allocation")
    print(f"\n[Demo] Lot snapshot saved to: {config.PLOTS_DIR}")


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smart Parking Space Allocation Using Reinforcement Learning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=["train", "evaluate", "all", "demo"],
                        default="all",
                        help="Execution mode.")
    parser.add_argument("--episodes",     type=int,   default=config.NUM_EPISODES)
    parser.add_argument("--rows",         type=int,   default=config.LOT_ROWS)
    parser.add_argument("--cols",         type=int,   default=config.LOT_COLS)
    parser.add_argument("--vehicles",     type=int,   default=config.NUM_VEHICLES_PER_EPISODE)
    parser.add_argument("--seed",         type=int,   default=config.RANDOM_SEED)
    parser.add_argument("--lr",           type=float, default=config.LEARNING_RATE)
    parser.add_argument("--gamma",        type=float, default=config.DISCOUNT_FACTOR)
    parser.add_argument("--epsilon",      type=float, default=config.EPSILON_START)
    parser.add_argument("--epsilon-decay",type=float, default=config.EPSILON_DECAY,
                        dest="epsilon_decay")
    parser.add_argument("--model",        type=str,
                        default=os.path.join(config.MODELS_DIR, "q_table.pkl"))
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()

    if args.mode == "train":
        run_train(args)
    elif args.mode == "evaluate":
        run_evaluate(args)
    elif args.mode == "all":
        run_all(args)
    elif args.mode == "demo":
        run_demo(args)
