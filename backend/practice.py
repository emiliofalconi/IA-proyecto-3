"""
Background rehearsal of previously visited maps in an isolated environment so
map memories stay fresh without affecting the live map or user edits.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from .dqn import DoubleDuelingDQNAgent
from .env import MuseumHeistEnv

PRACTICE_EVERY = 3


def _is_playable(key: Any) -> bool:
    if key == "varied":
        return True
    if isinstance(key, tuple) and len(key) == 2:
        level_id, seed = key
        return (
            isinstance(level_id, int)
            and not isinstance(level_id, bool)
            and (level_id != 0 or seed is not None)
        )
    return False


class MapPractice:
    """Plays previously visited maps in the background to refresh their rehearsal buffers."""

    def __init__(self) -> None:
        self.env = MuseumHeistEnv(level_id=1, num_agents=12)
        self._rng = random.Random()
        self._calls: int = 0
        self._key: Any = None
        self._obs: Optional[np.ndarray] = None
        self._pending: List[Deque[Tuple[np.ndarray, int, float]]] = []
        self._held: Dict[int, Tuple[int, int]] = {}
        self._rr_idx: int = 0

    def reset(self) -> None:
        """Forget any ongoing practice round."""
        self._key = None
        self._obs = None
        self._pending.clear()
        self._held.clear()

    def _start_round(self, key: Any) -> None:
        self._pending.clear()
        self._held.clear()
        self._key = key
        if key == "varied":
            self.env.load_random_map(self._rng)
        else:
            level_id, seed = key
            if level_id == 0:
                self.env.load_procedural(int(seed))
            else:
                self.env.load_level(int(level_id))
        self._obs = self.env.get_observations()

    def step(self, agent: DoubleDuelingDQNAgent) -> None:
        """Advance background practice by one step every PRACTICE_EVERY calls."""
        playable = [k for k in agent.rehearsal if _is_playable(k)]
        if agent.eval_mode or not playable:
            self.reset()
            return

        self._calls += 1
        if self._calls < PRACTICE_EVERY:
            return
        self._calls = 0

        if self._key is None or self._key not in agent.rehearsal:
            self._start_round(playable[self._rr_idx % len(playable)])
            self._rr_idx += 1

        assert self._obs is not None
        alive_before = np.array([a.alive for a in self.env.agents], dtype=np.bool_)
        actions, explores = agent.select_actions(
            self._obs, alive_before, epsilon=agent.eps_min, held=self._held
        )
        next_obs, rewards, dones, ep_done, _ = self.env.step(
            actions, explores=explores, record_events=False
        )
        agent.store_transitions(
            self._obs,
            actions,
            rewards,
            next_obs,
            dones,
            alive_before,
            pending=self._pending,
            replay=agent.rehearsal[self._key],
        )
        self._obs = next_obs
        if ep_done:
            self.reset()
