"""
run.py
======
Launcher for Smart Parking Space Allocation Using Reinforcement Learning.

Run this file to get an interactive menu:
    python run.py
"""

import os
import sys
import subprocess

# ── Make sure we are always running from the project folder ──────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)

# ── Set UTF-8 encoding for Windows console ───────────────────────────────────
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def clear():
    os.system("cls" if os.name == "nt" else "clear")

def banner():
    print("=" * 60)
    print("   Smart Parking Space Allocation")
    print("   Reinforcement Learning (Q-Learning) Project")
    print("=" * 60)
    print()

def run(cmd: list):
    """Run a command and return its exit code."""
    result = subprocess.run([sys.executable] + cmd)
    return result.returncode

def pause():
    input("\nPress Enter to return to the menu...")

# ─────────────────────────────────────────────────────────────────────────────
# Menu Actions
# ─────────────────────────────────────────────────────────────────────────────

def action_train():
    clear()
    banner()
    print("TRAIN THE Q-LEARNING AGENT")
    print("-" * 40)
    print("Default: 1000 episodes, 3x3 lot, 20 vehicles/episode")
    print()

    try:
        ep = input("Number of episodes [press Enter for 1000]: ").strip()
        episodes = int(ep) if ep else 1000

        rows_in = input("Lot rows    [press Enter for 3]: ").strip()
        rows = int(rows_in) if rows_in else 3

        cols_in = input("Lot columns [press Enter for 3]: ").strip()
        cols = int(cols_in) if cols_in else 3

        veh_in = input("Vehicles/episode [press Enter for 20]: ").strip()
        veh = int(veh_in) if veh_in else 20
    except ValueError:
        print("Invalid input. Using defaults.")
        episodes, rows, cols, veh = 1000, 3, 3, 20

    print()
    print(f"Training {episodes} episodes on {rows}x{cols} lot with {veh} vehicles...")
    print()

    code = run(["main.py", "--mode", "train",
                "--episodes", str(episodes),
                "--rows", str(rows),
                "--cols", str(cols),
                "--vehicles", str(veh)])

    if code == 0:
        print("\nTraining completed successfully!")
        print(f"Q-table saved to: models/q_table.pkl")
        print(f"Plots saved to:   results/plots/")
    else:
        print(f"\nTraining exited with code {code}.")

    pause()


def action_evaluate():
    clear()
    banner()
    print("EVALUATE: RL AGENT vs TRADITIONAL STRATEGY")
    print("-" * 40)
    print("Loads saved Q-table and compares with Nearest-Available.")
    print()
    code = run(["main.py", "--mode", "evaluate"])
    if code == 0:
        print("\nEvaluation complete. Comparison chart saved to results/plots/")
    pause()


def action_all():
    clear()
    banner()
    print("FULL PIPELINE: TRAIN + EVALUATE + ALL PLOTS")
    print("-" * 40)
    print("This will:")
    print("  1. Train the Q-Learning agent (500 episodes)")
    print("  2. Evaluate RL vs Traditional on 5 seeds")
    print("  3. Save all 7 result plots to results/plots/")
    print()
    code = run(["main.py", "--mode", "all", "--episodes", "500"])
    if code == 0:
        print("\nFull pipeline completed successfully!")
        print("Plots saved to: results/plots/")
    pause()


def action_demo():
    clear()
    banner()
    print("DEMO: SINGLE VEHICLE ALLOCATION")
    print("-" * 40)
    print("Shows one vehicle being allocated using the trained agent.")
    print()
    code = run(["main.py", "--mode", "demo"])
    pause()


def action_dashboard():
    clear()
    banner()
    print("STREAMLIT DASHBOARD")
    print("-" * 40)
    print("Starting the interactive dashboard...")
    print()
    print("Once running, open your browser at: http://localhost:8501")
    print("Press Ctrl+C in this window to stop the dashboard.")
    print()
    try:
        subprocess.run(["streamlit", "run", "dashboard/app.py"])
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    pause()


def action_tests():
    clear()
    banner()
    print("RUN UNIT TESTS")
    print("-" * 40)
    print()
    result = subprocess.run(["python", "-m", "pytest", "tests/", "-v"])
    if result.returncode == 0:
        print("\nAll tests passed!")
    else:
        print(f"\nSome tests failed (exit code {result.returncode}).")
    pause()


def action_view_plots():
    clear()
    banner()
    print("VIEW GENERATED PLOTS")
    print("-" * 40)
    plots_dir = os.path.join(PROJECT_DIR, "results", "plots")
    if not os.path.exists(plots_dir):
        print("No plots folder found yet. Run training first (option 1 or 3).")
    else:
        files = [f for f in os.listdir(plots_dir) if f.endswith(".png")]
        if not files:
            print("No plot files found yet. Run training first (option 1 or 3).")
        else:
            print(f"Found {len(files)} plot(s) in: {plots_dir}")
            print()
            for f in sorted(files):
                print(f"  {f}")
            print()
            print("Opening plots folder...")
            os.startfile(plots_dir) if os.name == "nt" else subprocess.run(["xdg-open", plots_dir])
    pause()


# ─────────────────────────────────────────────────────────────────────────────
# Main Menu
# ─────────────────────────────────────────────────────────────────────────────

MENU = [
    ("Train the RL Agent",                    action_train),
    ("Evaluate: RL vs Traditional Strategy",  action_evaluate),
    ("Full Pipeline (Train + Evaluate + Plots)", action_all),
    ("Demo: Single Vehicle Allocation",       action_demo),
    ("Launch Streamlit Dashboard",            action_dashboard),
    ("Run Unit Tests",                        action_tests),
    ("View Generated Plots",                  action_view_plots),
]

def main():
    while True:
        clear()
        banner()
        print("MAIN MENU — Choose an option:\n")
        for i, (label, _) in enumerate(MENU, 1):
            print(f"  [{i}]  {label}")
        print("  [0]  Exit")
        print()

        choice = input("Enter number: ").strip()

        if choice == "0":
            print("\nGoodbye!\n")
            break

        try:
            idx = int(choice) - 1
            if 0 <= idx < len(MENU):
                MENU[idx][1]()
            else:
                print("Invalid choice. Try again.")
                pause()
        except ValueError:
            print("Please enter a number.")
            pause()


if __name__ == "__main__":
    main()
