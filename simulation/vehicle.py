"""
simulation/vehicle.py
=====================
Vehicle dataclass for the Smart Parking RL project.

A Vehicle represents one vehicle that arrives at the parking lot.
It carries all attributes needed by the environment and evaluation pipeline.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass, field
from typing import Optional

import config


# ---------------------------------------------------------------------------
# Duration-class helper
# ---------------------------------------------------------------------------

def classify_duration(minutes: float) -> int:
    """Return a duration class integer for state encoding.

    Classes
    -------
    0 = short  (≤ DURATION_SHORT_MAX  minutes)
    1 = medium (≤ DURATION_MEDIUM_MAX minutes)
    2 = long   (> DURATION_MEDIUM_MAX minutes)
    """
    if minutes <= config.DURATION_SHORT_MAX:
        return 0
    elif minutes <= config.DURATION_MEDIUM_MAX:
        return 1
    else:
        return 2


# ---------------------------------------------------------------------------
# Vehicle
# ---------------------------------------------------------------------------

@dataclass
class Vehicle:
    """Represents a single vehicle that arrives at the parking lot.

    Attributes
    ----------
    vehicle_id         : Unique string identifier (e.g. "V001").
    arrival_time       : Simulated time step at which the vehicle arrives.
    expected_duration  : Expected parking duration in minutes.
    duration_class     : Discretised duration {0=short, 1=medium, 2=long}.
    assigned_space     : Space ID assigned by the strategy (set after allocation).
    search_distance    : Distance from entrance to assigned space (set after allocation).
    actual_entry_time  : Simulated time the vehicle enters its space.
    actual_exit_time   : Simulated time the vehicle vacates its space.
    reward_received    : Reward the RL agent earned for this allocation.
    """
    vehicle_id:        str
    arrival_time:      float
    expected_duration: float
    duration_class:    int = field(init=False)

    # Set after allocation
    assigned_space:    Optional[int]   = field(default=None, repr=False)
    search_distance:   Optional[float] = field(default=None, repr=False)
    actual_entry_time: Optional[float] = field(default=None, repr=False)
    actual_exit_time:  Optional[float] = field(default=None, repr=False)
    reward_received:   Optional[float] = field(default=None, repr=False)

    def __post_init__(self):
        """Compute derived fields after dataclass initialisation."""
        self.duration_class = classify_duration(self.expected_duration)

    @property
    def actual_duration(self) -> Optional[float]:
        """Actual time spent in the lot (if departed)."""
        if self.actual_entry_time is not None and self.actual_exit_time is not None:
            return self.actual_exit_time - self.actual_entry_time
        return None

    @property
    def duration_label(self) -> str:
        """Human-readable duration class label."""
        return ["short", "medium", "long"][self.duration_class]

    def __repr__(self) -> str:
        dur = f"{self.expected_duration:.0f}min ({self.duration_label})"
        space = f"Space {self.assigned_space}" if self.assigned_space else "unassigned"
        return f"Vehicle({self.vehicle_id} t={self.arrival_time:.1f} {dur} → {space})"
