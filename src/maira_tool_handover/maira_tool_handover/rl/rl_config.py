import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    GYMNASIUM_AVAILABLE = True
except ModuleNotFoundError:
    GYMNASIUM_AVAILABLE = False

    class _Env:
        metadata = {}

        def reset(self, *, seed=None, options=None):
            raise NotImplementedError

        def step(self, action):
            raise NotImplementedError

    class _Box:
        def __init__(self, low, high, shape=None, dtype=np.float32):
            self.low = np.array(low, dtype=dtype)
            self.high = np.array(high, dtype=dtype)
            self.shape = tuple(shape or self.low.shape)
            self.dtype = dtype

        def sample(self):
            return np.random.uniform(self.low, self.high).astype(self.dtype)

    class _Discrete:
        def __init__(self, n):
            self.n = int(n)

        def sample(self):
            return int(np.random.randint(0, self.n))

    class _SpacesModule:
        Box = _Box
        Discrete = _Discrete

    class _GymModule:
        Env = _Env

    gym = _GymModule()
    spaces = _SpacesModule()

try:
    from stable_baselines3 import DQN, PPO, SAC
    from stable_baselines3.common.callbacks import EvalCallback
    SB3_AVAILABLE = True
except ModuleNotFoundError:
    DQN = PPO = SAC = EvalCallback = None
    SB3_AVAILABLE = False


RL_ROOT = Path(__file__).resolve().parent
POLICY_DIR = RL_ROOT / "policies"
LOG_DIR = RL_ROOT / "logs"

OBJECT_TYPES = ["hammer", "screwdriver", "screw", "wrench", "plier"]
OBJECT_TYPE_TO_ID = {name: idx for idx, name in enumerate(OBJECT_TYPES)}
ACTION_SKIP = len(OBJECT_TYPES)


@dataclass
class GraspEpisodeSummary:
    total_reward: float
    success: bool
    contact: bool
    between_prongs: bool
    mini_lift_success: bool
    fell: bool
    jumped: bool
    mean_correction: float
    excessive_grip: bool
    failure_reason: str
    joint_cost_proxy: float = 0.0
    joint_cost_squared_proxy: float = 0.0
    makespan_proxy: float = 0.0
    path_length_proxy: float = 0.0
    force_proxy: float = 0.0
    peak_force_proxy: float = 0.0
    average_force_proxy: float = 0.0
    tracking_error_proxy: float = 0.0
    smoothness_proxy: float = 0.0
    latency_ms: float = 0.0


@dataclass
class OrderingEpisodeSummary:
    total_reward: float
    completion_rate: float
    completed_all: bool
    total_distance: float
    failures: int
    retries: int
    steps: int
    order_violations: int
    joint_cost_proxy: float = 0.0
    joint_cost_squared_proxy: float = 0.0
    makespan_proxy: float = 0.0
    path_length_proxy: float = 0.0
    force_proxy: float = 0.0
    tracking_error_proxy: float = 0.0
    smoothness_proxy: float = 0.0
    latency_ms: float = 0.0
    sequencing_accuracy: float = 0.0
    ambiguity_success: bool = False


def ensure_rl_dirs():
    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, payload: dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
        temp_path = Path(handle.name)
    os.replace(temp_path, path)


def seeded_rng(seed: int | None):
    return np.random.default_rng(seed if seed is not None else random.randrange(1 << 30))


def angle_wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def l2_norm(values) -> float:
    array = np.asarray(values, dtype=np.float32)
    return float(np.linalg.norm(array))


def dataclass_to_dict(summary):
    return asdict(summary)


def make_missing_dependency_error(name: str) -> RuntimeError:
    return RuntimeError(
        f"{name} is not installed. Use rl_requirements.txt in the workspace root "
        "or the existing project .venv before running this training script."
    )
