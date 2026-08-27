"""
evaluation/evaluate.py
=======================
Evaluation pipeline for the Smart Parking RL project.

This module runs both the trained Q-Learning agent and the traditional
baseline strategy across multiple seeds and computes comparison metrics.

Metrics Computed
----------------
  avg_search_distance  : Average distance from entrance to assigned space.
  avg_congestion       : Average zone congestion during episode.
  space_utilisation    : Fraction of the lot that was utilised.
  num_allocations      : Number of successful allocations.

Percentage Improvement Formula
-------------------------------
  improvement (%) = ((traditional - rl) / traditional) × 100

  Positive value = RL is better (lower is better for distance/congestion).
  Negative value = traditional is better (should be rare for a trained agent).

Note: For space_utilisation, improvement is calculated differently since
higher utilisation is better:
  improvement (%) = ((rl - traditional) / max(traditional, 1e-9)) × 100
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

import config
from environment.parking_environment import ParkingEnvironment
from agent.q_learning_agent import QLearningAgent
from baselines.traditional_parking import NearestAvailableStrategy
from simulation.simulator import ParkingSimulator


# ---------------------------------------------------------------------------
# EvaluationResults
# ---------------------------------------------------------------------------

@dataclass
class EvaluationResults:
    """Stores mean ± std for each metric across seeds.

    Attributes match simulator.evaluate_over_seeds() output keys.
    """
    strategy_name: str
    seeds: List[int]

    avg_search_distance_mean: float = 0.0
    avg_search_distance_std:  float = 0.0
    avg_congestion_mean:      float = 0.0
    avg_congestion_std:       float = 0.0
    space_utilisation_mean:   float = 0.0
    space_utilisation_std:    float = 0.0
    num_allocations_mean:     float = 0.0
    num_allocations_std:      float = 0.0

    @classmethod
    def from_dict(cls, name: str, seeds: List[int], d: dict) -> "EvaluationResults":
        return cls(
            strategy_name                = name,
            seeds                        = seeds,
            avg_search_distance_mean     = d.get("avg_search_distance_mean", 0.0),
            avg_search_distance_std      = d.get("avg_search_distance_std",  0.0),
            avg_congestion_mean          = d.get("avg_congestion_mean",      0.0),
            avg_congestion_std           = d.get("avg_congestion_std",       0.0),
            space_utilisation_mean       = d.get("space_utilisation_mean",   0.0),
            space_utilisation_std        = d.get("space_utilisation_std",    0.0),
            num_allocations_mean         = d.get("num_allocations_mean",     0.0),
            num_allocations_std          = d.get("num_allocations_std",      0.0),
        )

    def as_display_dict(self) -> dict:
        return {
            "Average Search Distance": f"{self.avg_search_distance_mean:.3f} ± {self.avg_search_distance_std:.3f}",
            "Average Congestion":      f"{self.avg_congestion_mean:.3f} ± {self.avg_congestion_std:.3f}",
            "Space Utilisation":       f"{self.space_utilisation_mean:.3f} ± {self.space_utilisation_std:.3f}",
            "Avg Allocations":         f"{self.num_allocations_mean:.1f} ± {self.num_allocations_std:.1f}",
        }


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class Evaluator:
    """Evaluates strategies over multiple seeds and computes comparison metrics.

    Parameters
    ----------
    env       : ParkingEnvironment — shared environment.
    simulator : ParkingSimulator — shared simulator.
    seeds     : List of random seeds for evaluation.
    """

    def __init__(
        self,
        env:       ParkingEnvironment,
        simulator: ParkingSimulator,
        seeds:     List[int] = config.EVAL_SEEDS,
    ):
        self.env       = env
        self.simulator = simulator
        self.seeds     = seeds

    def evaluate_rl(self, agent: QLearningAgent) -> EvaluationResults:
        """Evaluate the Q-Learning agent in greedy mode across all seeds.

        Parameters
        ----------
        agent : Trained QLearningAgent.

        Returns
        -------
        EvaluationResults for the RL strategy.
        """
        print(f"\n[Eval] Evaluating RL agent over seeds: {self.seeds}")
        raw = self.simulator.evaluate_over_seeds(agent, self.seeds, is_rl=True)
        result = EvaluationResults.from_dict("Q-Learning (RL)", self.seeds, raw)
        self._print_results(result)
        return result

    def evaluate_traditional(self, strategy=None) -> EvaluationResults:
        """Evaluate the nearest-available strategy across all seeds.

        Parameters
        ----------
        strategy : Traditional strategy (defaults to NearestAvailableStrategy).

        Returns
        -------
        EvaluationResults for the traditional strategy.
        """
        if strategy is None:
            strategy = NearestAvailableStrategy()
        print(f"\n[Eval] Evaluating traditional strategy over seeds: {self.seeds}")
        raw = self.simulator.evaluate_over_seeds(strategy, self.seeds, is_rl=False)
        result = EvaluationResults.from_dict("Nearest-Available (Traditional)", self.seeds, raw)
        self._print_results(result)
        return result

    def compare(
        self,
        rl_results:   EvaluationResults,
        trad_results: EvaluationResults,
    ) -> dict:
        """Compute percentage improvements of RL over traditional.

        Returns
        -------
        comparison : dict with keys (metric, traditional, rl, improvement_pct).
        """
        def improvement_lower_better(trad: float, rl: float) -> float:
            """For metrics where lower = better (distance, congestion)."""
            if abs(trad) < 1e-9:
                return 0.0
            return ((trad - rl) / trad) * 100

        def improvement_higher_better(trad: float, rl: float) -> float:
            """For metrics where higher = better (utilisation)."""
            if abs(trad) < 1e-9:
                return 0.0
            return ((rl - trad) / trad) * 100

        comparison = {
            "avg_search_distance": {
                "metric":          "Average Search Distance",
                "traditional":     trad_results.avg_search_distance_mean,
                "rl":              rl_results.avg_search_distance_mean,
                "improvement_pct": improvement_lower_better(
                    trad_results.avg_search_distance_mean,
                    rl_results.avg_search_distance_mean,
                ),
                "better":          "lower",
            },
            "avg_congestion": {
                "metric":          "Average Congestion",
                "traditional":     trad_results.avg_congestion_mean,
                "rl":              rl_results.avg_congestion_mean,
                "improvement_pct": improvement_lower_better(
                    trad_results.avg_congestion_mean,
                    rl_results.avg_congestion_mean,
                ),
                "better":          "lower",
            },
            "space_utilisation": {
                "metric":          "Space Utilisation",
                "traditional":     trad_results.space_utilisation_mean,
                "rl":              rl_results.space_utilisation_mean,
                "improvement_pct": improvement_higher_better(
                    trad_results.space_utilisation_mean,
                    rl_results.space_utilisation_mean,
                ),
                "better":          "higher",
            },
        }

        self._print_comparison(comparison)
        return comparison

    # ------------------------------------------------------------------
    # Pretty Printing
    # ------------------------------------------------------------------
    def _print_results(self, r: EvaluationResults) -> None:
        print(f"\n  -- {r.strategy_name} --")
        for k, v in r.as_display_dict().items():
            print(f"    {k:30s}: {v}")

    def _print_comparison(self, comparison: dict) -> None:
        print(f"\n{'='*70}")
        print(f"  COMPARISON: Traditional vs Q-Learning")
        print(f"{'='*70}")
        print(f"  {'Metric':<28} {'Traditional':>14} {'RL':>14} {'Improvement':>12}")
        print(f"  {'-'*68}")
        for key, d in comparison.items():
            imp = d["improvement_pct"]
            arrow = "(+)" if imp > 0 else "(-)"
            print(f"  {d['metric']:<28} {d['traditional']:>14.4f} {d['rl']:>14.4f} "
                  f"  {arrow}{abs(imp):>7.2f}%")
        print(f"{'='*70}")
        print("  Note: For Distance/Congestion, positive improvement = RL is better.")
        print("        For Utilisation, positive improvement = RL is better.\n")
