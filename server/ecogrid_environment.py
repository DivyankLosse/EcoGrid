import threading
from typing import Any, Dict
from uuid import uuid4

from pydantic import BaseModel, Field

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

from env.action_utils import coerce_grid_action
from env.environment import TASK_CONFIGS, EcoGridEnv
from models.schemas import GridAction, GridState

VALID_TASKS = tuple(TASK_CONFIGS)


class EnvError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class ServerObservation(BaseModel):
    observation: GridState
    reward: float
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)


class _SharedEpisode:
    """One simulator shared by all HTTP requests: openenv builds a new environment object per request."""

    env: EcoGridEnv | None = None
    episode_id: str = ""
    step_count: int = 0
    lock = threading.Lock()


class ServerEcoGridEnv(Environment):
    SUPPORTS_CONCURRENT_SESSIONS: bool = False

    def __init__(self):
        if _SharedEpisode.env is None:
            _SharedEpisode.env = EcoGridEnv()
            _SharedEpisode.episode_id = str(uuid4())

    def reset(self, task: str = "easy", seed: int = 42) -> ServerObservation:
        if task not in VALID_TASKS:
            raise EnvError(422, f"Unknown task '{task}'. Use one of: {', '.join(VALID_TASKS)}.")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise EnvError(422, "seed must be an integer.")
        with _SharedEpisode.lock:
            initial_state = _SharedEpisode.env.reset(task=task, seed=seed)
            _SharedEpisode.episode_id = str(uuid4())
            _SharedEpisode.step_count = 0
        return ServerObservation(observation=initial_state, reward=0.0, done=False, info={"task": task, "seed": seed})

    def step(self, action: GridAction | dict) -> ServerObservation:
        safe_default = GridAction(renewable_ratio=0.5, fossil_ratio=0.5, battery_action=0.0)
        parsed_action, action_warning = coerce_grid_action(action_like=action, default_action=safe_default)
        with _SharedEpisode.lock:
            env = _SharedEpisode.env
            if env.is_done:
                raise EnvError(409, "No active episode. Call /reset first (or the episode has ended).")
            try:
                result = env.step(parsed_action)
            except Exception as exc:
                raise EnvError(500, f"step failed: {type(exc).__name__}: {exc}") from exc
            _SharedEpisode.step_count += 1
        info = dict(result.info)
        if action_warning:
            info["action_warning"] = action_warning
        return ServerObservation(observation=result.observation, reward=result.reward, done=result.done, info=info)

    @property
    def state(self) -> State:
        return State(episode_id=_SharedEpisode.episode_id, step_count=_SharedEpisode.step_count)
