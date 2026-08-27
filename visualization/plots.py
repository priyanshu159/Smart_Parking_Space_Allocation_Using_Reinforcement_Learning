"""
visualization/plots.py
=======================
All Matplotlib visualisations for the Smart Parking RL project.

Plots generated
---------------
  1. Training Reward Curve
  2. Moving Average Reward
  3. Epsilon Decay
  4. Search Distance over Training
  5. Congestion over Training
  6. Space Utilisation over Training
  7. Traditional vs RL Comparison (bar charts)
  8. Parking Lot Occupancy Grid

All figures are saved to results/plots/.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import List, Optional, Dict

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for all environments)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import config
from training.train import TrainingHistory
from evaluation.evaluate import EvaluationResults


# ---------------------------------------------------------------------------
# ParkingPlotter
# ---------------------------------------------------------------------------

class ParkingPlotter:
    """Creates and saves all visualisations for the project.

    Parameters
    ----------
    save_dir : Directory where plot files are saved.
    dpi      : Figure resolution.
    """

    # Colour palette — avoids generic red/blue/green
    COLORS = {
        "rl":         "#4C9BE8",   # steel blue  — RL strategy
        "trad":       "#E8854C",   # burnt orange — traditional
        "reward":     "#6BCB77",   # sage green  — reward curves
        "epsilon":    "#FFD700",   # gold        — epsilon
        "congestion": "#C77DFF",   # lavender    — congestion
        "util":       "#4CC9F0",   # sky         — utilisation
        "distance":   "#F4A261",   # amber       — distance
        "free":       "#2EC4B6",   # teal        — free parking space
        "occupied":   "#E63946",   # crimson     — occupied space
        "highlight":  "#FFD60A",   # yellow      — newly assigned
        "grid_bg":    "#1A1A2E",   # dark navy   — background
        "text":       "#FFFFFF",
    }

    def __init__(
        self,
        save_dir: str = config.PLOTS_DIR,
        dpi:      int = 120,
    ):
        self.save_dir = save_dir
        self.dpi      = dpi
        os.makedirs(save_dir, exist_ok=True)

        # Global style
        plt.rcParams.update({
            "figure.facecolor":  "#1A1A2E",
            "axes.facecolor":    "#16213E",
            "axes.edgecolor":    "#E0E0E0",
            "axes.labelcolor":   "#E0E0E0",
            "xtick.color":       "#E0E0E0",
            "ytick.color":       "#E0E0E0",
            "text.color":        "#E0E0E0",
            "grid.color":        "#2A2A4A",
            "grid.linestyle":    "--",
            "grid.alpha":        0.5,
            "legend.facecolor":  "#16213E",
            "legend.edgecolor":  "#4C9BE8",
            "font.family":       "DejaVu Sans",
        })

    def _save(self, fig: plt.Figure, filename: str) -> str:
        """Save figure and return the full path."""
        path = os.path.join(self.save_dir, filename)
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"[Plot] Saved -> {path}")
        return path

    # ------------------------------------------------------------------
    # Plot 1 & 2: Training Reward + Moving Average
    # ------------------------------------------------------------------

    def plot_training_rewards(
        self,
        history: TrainingHistory,
        window: int = 50,
    ) -> str:
        """Plot raw episode rewards and smoothed moving average."""
        rewards = history.episode_rewards
        episodes = list(range(1, len(rewards) + 1))
        ma = history.moving_average(window)
        ma_episodes = list(range(window, len(rewards) + 1))

        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=False)
        fig.suptitle("Training Reward Curves", fontsize=16, fontweight="bold",
                     color=self.COLORS["text"])

        # Raw reward
        ax1 = axes[0]
        ax1.plot(episodes, rewards, color=self.COLORS["reward"],
                 linewidth=0.6, alpha=0.6, label="Episode Reward")
        ax1.set_ylabel("Total Reward", fontsize=11)
        ax1.set_title("Episode Reward per Training Episode", fontsize=12)
        ax1.legend(loc="lower right")
        ax1.grid(True)

        # Moving average
        ax2 = axes[1]
        ax2.plot(ma_episodes, ma, color=self.COLORS["rl"],
                 linewidth=2.0, label=f"Moving Avg (window={window})")
        ax2.set_xlabel("Episode", fontsize=11)
        ax2.set_ylabel("Avg Reward", fontsize=11)
        ax2.set_title(f"Moving Average Reward (window={window})", fontsize=12)
        ax2.legend(loc="lower right")
        ax2.grid(True)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        return self._save(fig, "01_training_rewards.png")

    # ------------------------------------------------------------------
    # Plot 3: Epsilon Decay
    # ------------------------------------------------------------------

    def plot_epsilon_decay(self, history: TrainingHistory) -> str:
        """Plot epsilon value across training episodes."""
        episodes = list(range(1, len(history.epsilon_values) + 1))
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.suptitle("Exploration Rate (ε) Decay", fontsize=15, fontweight="bold",
                     color=self.COLORS["text"])

        ax.plot(episodes, history.epsilon_values, color=self.COLORS["epsilon"],
                linewidth=2.0, label="Epsilon (ε)")
        ax.axhline(y=config.EPSILON_MIN, color="#FF6B6B", linestyle="--",
                   linewidth=1.5, label=f"ε_min = {config.EPSILON_MIN}")
        ax.set_xlabel("Episode", fontsize=11)
        ax.set_ylabel("Epsilon (ε)", fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        return self._save(fig, "02_epsilon_decay.png")

    # ------------------------------------------------------------------
    # Plot 4: Search Distance over Training
    # ------------------------------------------------------------------

    def plot_search_distance_training(self, history: TrainingHistory) -> str:
        """Plot average search distance over training episodes."""
        episodes = list(range(1, len(history.avg_search_distances) + 1))
        dists = history.avg_search_distances
        window = min(50, len(dists))
        ma = np.convolve(dists, np.ones(window)/window, mode="valid")
        ma_eps = list(range(window, len(dists) + 1))

        fig, ax = plt.subplots(figsize=(10, 5))
        fig.suptitle("Average Search Distance During Training",
                     fontsize=15, fontweight="bold", color=self.COLORS["text"])

        ax.plot(episodes, dists, color=self.COLORS["distance"],
                linewidth=0.7, alpha=0.5, label="Per-episode")
        ax.plot(ma_eps, ma, color="#FF6B6B",
                linewidth=2.0, label=f"Moving Avg (window={window})")
        ax.set_xlabel("Episode", fontsize=11)
        ax.set_ylabel("Avg Search Distance (grid units)", fontsize=11)
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        return self._save(fig, "03_search_distance_training.png")

    # ------------------------------------------------------------------
    # Plot 5: Congestion over Training
    # ------------------------------------------------------------------

    def plot_congestion_training(self, history: TrainingHistory) -> str:
        """Plot average congestion over training episodes."""
        episodes = list(range(1, len(history.avg_congestion) + 1))
        congs = history.avg_congestion
        window = min(50, len(congs))
        ma = np.convolve(congs, np.ones(window)/window, mode="valid")
        ma_eps = list(range(window, len(congs) + 1))

        fig, ax = plt.subplots(figsize=(10, 5))
        fig.suptitle("Average Congestion During Training",
                     fontsize=15, fontweight="bold", color=self.COLORS["text"])

        ax.plot(episodes, congs, color=self.COLORS["congestion"],
                linewidth=0.7, alpha=0.5, label="Per-episode")
        ax.plot(ma_eps, ma, color=self.COLORS["rl"],
                linewidth=2.0, label=f"Moving Avg (window={window})")
        ax.set_xlabel("Episode", fontsize=11)
        ax.set_ylabel("Congestion Ratio", fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        return self._save(fig, "04_congestion_training.png")

    # ------------------------------------------------------------------
    # Plot 6: Space Utilisation over Training
    # ------------------------------------------------------------------

    def plot_utilisation_training(self, history: TrainingHistory) -> str:
        """Plot space utilisation over training episodes."""
        episodes = list(range(1, len(history.space_utilisation) + 1))
        utils = history.space_utilisation

        fig, ax = plt.subplots(figsize=(10, 5))
        fig.suptitle("Space Utilisation During Training",
                     fontsize=15, fontweight="bold", color=self.COLORS["text"])

        ax.plot(episodes, utils, color=self.COLORS["util"],
                linewidth=1.0, alpha=0.7, label="Utilisation")
        ax.set_xlabel("Episode", fontsize=11)
        ax.set_ylabel("Utilisation Ratio", fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        return self._save(fig, "05_utilisation_training.png")

    # ------------------------------------------------------------------
    # Plot 7: Traditional vs RL Comparison (bar charts)
    # ------------------------------------------------------------------

    def plot_comparison(
        self,
        rl_results:   EvaluationResults,
        trad_results: EvaluationResults,
    ) -> str:
        """4-panel bar chart comparing RL vs traditional on all key metrics."""
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fig.suptitle("Q-Learning vs Traditional Strategy — Evaluation Comparison",
                     fontsize=15, fontweight="bold", color=self.COLORS["text"])

        metrics = [
            {
                "title":       "Average Search Distance",
                "unit":        "(grid units)",
                "rl":          rl_results.avg_search_distance_mean,
                "rl_std":      rl_results.avg_search_distance_std,
                "trad":        trad_results.avg_search_distance_mean,
                "trad_std":    trad_results.avg_search_distance_std,
                "lower_better": True,
            },
            {
                "title":       "Average Congestion",
                "unit":        "(zone ratio)",
                "rl":          rl_results.avg_congestion_mean,
                "rl_std":      rl_results.avg_congestion_std,
                "trad":        trad_results.avg_congestion_mean,
                "trad_std":    trad_results.avg_congestion_std,
                "lower_better": True,
            },
            {
                "title":       "Space Utilisation",
                "unit":        "(ratio)",
                "rl":          rl_results.space_utilisation_mean,
                "rl_std":      rl_results.space_utilisation_std,
                "trad":        trad_results.space_utilisation_mean,
                "trad_std":    trad_results.space_utilisation_std,
                "lower_better": False,
            },
            {
                "title":       "Successful Allocations",
                "unit":        "(count)",
                "rl":          rl_results.num_allocations_mean,
                "rl_std":      rl_results.num_allocations_std,
                "trad":        trad_results.num_allocations_mean,
                "trad_std":    trad_results.num_allocations_std,
                "lower_better": False,
            },
        ]

        for ax, m in zip(axes.flat, metrics):
            labels  = ["Traditional", "Q-Learning"]
            values  = [m["trad"],     m["rl"]]
            errors  = [m["trad_std"], m["rl_std"]]
            colors  = [self.COLORS["trad"], self.COLORS["rl"]]

            bars = ax.bar(labels, values, yerr=errors, capsize=6,
                          color=colors, width=0.5, edgecolor="#FFFFFF", linewidth=0.5)

            # Annotate bars
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + max(errors) * 0.1,
                        f"{val:.3f}",
                        ha="center", va="bottom", fontsize=10,
                        color=self.COLORS["text"])

            ax.set_title(f"{m['title']} {m['unit']}", fontsize=11)
            ax.set_ylabel(m["unit"], fontsize=9)
            ax.grid(True, axis="y")

            # Add "lower/higher is better" note
            note = "(lower is better)" if m["lower_better"] else "(higher is better)"
            ax.text(0.97, 0.97, note, transform=ax.transAxes,
                    ha="right", va="top", fontsize=8,
                    color="#AAAAAA", style="italic")

        fig.tight_layout(rect=[0, 0, 1, 0.95])
        return self._save(fig, "06_comparison.png")

    # ------------------------------------------------------------------
    # Plot 8: Parking Lot Occupancy Grid
    # ------------------------------------------------------------------

    def plot_parking_lot(
        self,
        env,
        highlight_space_id: Optional[int] = None,
        title: str = "Parking Lot Occupancy",
    ) -> str:
        """Visualise the current parking lot as a colour-coded grid.

        Colours
        -------
        Teal  = free space
        Red   = occupied space
        Yellow = highlighted (newly assigned) space
        """
        rows, cols = env.rows, env.cols
        fig, ax = plt.subplots(figsize=(max(5, cols * 1.8), max(4, rows * 1.8)))
        fig.patch.set_facecolor(self.COLORS["grid_bg"])
        ax.set_facecolor(self.COLORS["grid_bg"])
        fig.suptitle(title, fontsize=14, fontweight="bold", color=self.COLORS["text"])

        for space in env.spaces:
            r, c = space.row, space.col
            if space.space_id == highlight_space_id:
                color = self.COLORS["highlight"]
                text_color = "#000000"
            elif space.occupied:
                color = self.COLORS["occupied"]
                text_color = "#FFFFFF"
            else:
                color = self.COLORS["free"]
                text_color = "#000000"

            rect = mpatches.FancyBboxPatch(
                (c + 0.05, rows - r - 0.95), 0.9, 0.9,
                boxstyle="round,pad=0.05",
                linewidth=1.5,
                edgecolor="#FFFFFF",
                facecolor=color,
            )
            ax.add_patch(rect)

            # Space ID
            ax.text(c + 0.5, rows - r - 0.5, str(space.space_id),
                    ha="center", va="center", fontsize=13,
                    fontweight="bold", color=text_color)

            # Status label
            label = "FREE" if not space.occupied else "OCC"
            if space.space_id == highlight_space_id:
                label = "NEW"
            ax.text(c + 0.5, rows - r - 0.78, label,
                    ha="center", va="center", fontsize=7.5, color=text_color)

        # Entrance / Exit labels — dynamically positioned
        # IN  → top-left corner (Space 1, row=0, col=0)
        # OUT → bottom-right corner (last space, row=rows-1, col=cols-1)
        ax.text(-0.15, rows - 0.5,
                f"IN\n(Space 1)",
                ha="center", va="center",
                fontsize=8, color="#4CC9F0", fontweight="bold")
        last_space_id = rows * cols
        ax.text(cols + 0.15, 0.5,
                f"OUT\n(Space {last_space_id})",
                ha="center", va="center",
                fontsize=8, color="#FFD60A", fontweight="bold")

        ax.set_xlim(-0.3, cols + 0.3)
        ax.set_ylim(-0.2, rows + 0.2)
        ax.axis("off")

        # Legend
        legend_patches = [
            mpatches.Patch(color=self.COLORS["free"],      label="Free"),
            mpatches.Patch(color=self.COLORS["occupied"],  label="Occupied"),
            mpatches.Patch(color=self.COLORS["highlight"], label="Newly Assigned"),
        ]
        ax.legend(handles=legend_patches, loc="lower center",
                  bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=9,
                  framealpha=0.3)

        occ = sum(1 for s in env.spaces if s.occupied)
        ax.set_title(f"Occupancy: {occ}/{env.num_spaces} spaces",
                     fontsize=10, color="#AAAAAA", pad=5)

        fig.tight_layout()
        return self._save(fig, "07_parking_lot.png")

    # ------------------------------------------------------------------
    # Generate All Training Plots at Once
    # ------------------------------------------------------------------

    def generate_all_training_plots(self, history: TrainingHistory) -> List[str]:
        """Convenience method: generate all training-related plots."""
        paths = []
        paths.append(self.plot_training_rewards(history))
        paths.append(self.plot_epsilon_decay(history))
        paths.append(self.plot_search_distance_training(history))
        paths.append(self.plot_congestion_training(history))
        paths.append(self.plot_utilisation_training(history))
        return paths
