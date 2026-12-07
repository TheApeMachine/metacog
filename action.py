from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Optional
import math
import numpy as np


class ActionType(IntEnum):
    EXPLOIT = 0    # Low-temp continuation / refinement of current draft
    EXPLORE = 1    # High-temp fresh fork (clears poisoned draft, keeps negative notes)
    CHALLENGE = 2  # Medium-temp critique & repair targeting weakest JEV dimensions
    INSPECT = 3    # External 12-D JEV evaluation + workspace tests / benchmark verifier
    STOP = 4       # Commit current verified/complete draft
    BROWSE = 5     # Real headless Chromium web browser grounding tool
    WORKSPACE = 6  # Sandboxed Docker/local project workspace & terminal tool
    MEMORY = 7     # Interactive Hindsight MCP memory exploration (recall, reflect, mental models, directives, etc.)


@dataclass(frozen=True)
class ActionSpec:
    action: ActionType
    name: str
    temperature: float
    epistemic: bool


ACTION_SPECS: Dict[ActionType, ActionSpec] = {
    ActionType.EXPLOIT:   ActionSpec(ActionType.EXPLOIT,   "EXPLOIT",   0.35, False),
    ActionType.EXPLORE:   ActionSpec(ActionType.EXPLORE,   "EXPLORE",   0.95, True),
    ActionType.CHALLENGE: ActionSpec(ActionType.CHALLENGE, "CHALLENGE", 0.75, True),
    ActionType.INSPECT:   ActionSpec(ActionType.INSPECT,   "INSPECT",   0.10, True),
    ActionType.STOP:      ActionSpec(ActionType.STOP,      "STOP",      0.00, False),
    ActionType.BROWSE:    ActionSpec(ActionType.BROWSE,    "BROWSE",    0.15, True),
    ActionType.WORKSPACE: ActionSpec(ActionType.WORKSPACE, "WORKSPACE", 0.20, True),
    ActionType.MEMORY:    ActionSpec(ActionType.MEMORY,    "MEMORY",    0.15, True),
}
ALL_ACTIONS: List[ActionType] = list(ActionType)
CORE_ACTIONS: List[ActionType] = [
    ActionType.EXPLOIT, ActionType.EXPLORE, ActionType.CHALLENGE, ActionType.INSPECT, ActionType.STOP
]


def encode_action_vec(action: Optional[ActionType], temp: Optional[float] = None) -> np.ndarray:
    vec = np.zeros(len(ALL_ACTIONS) + 1, dtype=np.float64)
    if action is not None:
        vec[int(action)] = 1.0
        vec[-1] = math.tanh(ACTION_SPECS[action].temperature if temp is None else temp)
    return vec
