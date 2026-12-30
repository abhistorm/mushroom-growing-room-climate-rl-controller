"""Mushroom growing room climate control with tabular Double Q-learning.

Synthetic simulation for control research; see README for honest scope.
"""
from .agent import DoubleQAgent, discretise
from .baselines import (FixedScheduleController, GreedyOracleController,
                        ThresholdController)
from .evaluation import RLController, evaluate_controllers, train_agent
from .simulator import MushroomRoomEnv, STAGES, RoomState, step_dynamics
from .weather import REGIMES, generate_weather

__all__ = [
    "DoubleQAgent", "discretise", "FixedScheduleController",
    "GreedyOracleController", "ThresholdController", "RLController",
    "evaluate_controllers", "train_agent", "MushroomRoomEnv", "STAGES",
    "RoomState", "step_dynamics", "REGIMES", "generate_weather",
]
__version__ = "1.0.0"
