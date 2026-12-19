"""Minimal assertion-based tests for MuseumHeistEnv 32-dim state and config."""

from __future__ import annotations

import math
import random

from typing import Tuple

import numpy as np

from .env import MuseumHeistEnv, STATE_DIM
from .maps import LaserSpec, _generate_museum, build_level, build_procedural_level, dist_point_to_segment
from .playable import is_playable


def _bruteforce_nearest_threats(env: MuseumHeistEnv, x: float, y: float) -> Tuple[np.ndarray, np.ndarray]:
    sim_clock = env.step_count + env.phase_shift
    lasers = []
    for ls in env.map.lasers:
        active, warning, phase = ls.state_at(sim_clock)
        d, cx, cy = dist_point_to_segment(x, y, ls.x1, ls.y1, ls.x2, ls.y2)
        state = 1.0 if active else (0.5 if warning else -0.5)
        lasers.append((d, cx - x, cy - y, state, phase))
    lasers.sort(key=lambda item: item[0])

    watchers = []
    for g in env.guards:
        watchers.append((math.hypot(g.x - x, g.y - y), g.x - x, g.y - y, math.cos(g.facing), math.sin(g.facing)))
    for c in env.cameras:
        watchers.append((math.hypot(c.spec.x - x, c.spec.y - y), c.spec.x - x, c.spec.y - y, math.cos(c.facing), math.sin(c.facing)))
    watchers.sort(key=lambda item: item[0])

    prox = np.ones(2, dtype=np.float32)
    slots = np.zeros(8, dtype=np.float32)
    if lasers and lasers[0][0] <= 240.0:
        d, dx, dy, state, phase = lasers[0]
        prox[0] = min(1.0, d / 220.0)
        slots[0] = max(-1.0, min(1.0, dx / 220.0))
        slots[1] = max(-1.0, min(1.0, dy / 220.0))
        slots[2] = state
        slots[3] = phase
    else:
        slots[2] = -0.5

    if watchers and watchers[0][0] <= 260.0:
        d, dx, dy, fx, fy = watchers[0]
        prox[1] = min(1.0, d / 250.0)
        slots[4] = max(-1.0, min(1.0, dx / 250.0))
        slots[5] = max(-1.0, min(1.0, dy / 250.0))
        slots[6] = fx
        slots[7] = fy

    return prox, slots


def test_observation_shape_and_nearest_threats() -> None:
    assert STATE_DIM == 32
    env = MuseumHeistEnv(level_id=3, num_agents=5)
    obs = env.get_observations()
    assert obs.shape == (5, 32), f"expected (5, 32), got {obs.shape}"
    assert obs.dtype == np.float32

    positions = [
        env.map.spawn,
        env.map.diamond,
        env.map.exit_pos,
        (env.map.width * 0.5, env.map.height * 0.5),
        (180.0, 220.0),
        (620.0, 320.0),
    ]
    for idx, (px, py) in enumerate(positions):
        a = env.agents[idx % len(env.agents)]
        a.alive = True
        a.x, a.y = px, py
        got = env.get_observations()[idx % len(env.agents)]
        exp_prox, exp_slots = _bruteforce_nearest_threats(env, px, py)
        assert np.allclose(got[4:6], exp_prox, atol=1e-6), (
            f"pos {(px, py)}: got prox {got[4:6].tolist()} != expected {exp_prox.tolist()}"
        )
        assert np.allclose(got[22:30], exp_slots, atol=1e-6), (
            f"pos {(px, py)}: got slots {got[22:30].tolist()} != expected {exp_slots.tolist()}"
        )


def test_load_random_map_deterministic_and_keeps_episode() -> None:
    env1 = MuseumHeistEnv(level_id=1, num_agents=2)
    env2 = MuseumHeistEnv(level_id=1, num_agents=2)
    env1.episode = 17
    env2.episode = 17

    rng1 = random.Random(2026)
    rng2 = random.Random(2026)
    for _ in range(8):
        random.seed(77)
        env1.load_random_map(rng1)
        random.seed(77)
        env2.load_random_map(rng2)
        assert env1.level_id == env2.level_id
        assert env1.seed == env2.seed
        assert env1.map.name == env2.map.name
        assert env1.episode == 17
        assert env2.episode == 17


def test_reward_weights_affect_rewards() -> None:
    # progress_weight scaling on a safe step toward diamond
    random.seed(99)
    env_low = MuseumHeistEnv(level_id=1, num_agents=1, progress_weight=0.01)
    random.seed(99)
    env_high = MuseumHeistEnv(level_id=1, num_agents=1, progress_weight=0.5)

    for e in (env_low, env_high):
        e.guards = []
        e.cameras = []
        e.map.lasers = []

    _, r_low, _, _, _ = env_low.step([3], record_events=False)
    _, r_high, _, _, _ = env_high.step([3], record_events=False)
    assert r_high[0] > r_low[0], f"expected higher reward with larger progress_weight: {r_high[0]} vs {r_low[0]}"

    # elim_penalty scaling on laser elimination
    random.seed(99)
    env_p1 = MuseumHeistEnv(level_id=1, num_agents=1, elim_penalty=5.0)
    random.seed(99)
    env_p2 = MuseumHeistEnv(level_id=1, num_agents=1, elim_penalty=40.0)

    for e in (env_p1, env_p2):
        e.guards = []
        e.cameras = []
        ls = e.map.lasers[0]
        # Force laser active on next step and place agent directly on it
        sim_clock = e.step_count + 1 + e.phase_shift
        for off in range(ls.on_steps + ls.off_steps):
            if ls.state_at(e.step_count + 1 + off)[0]:
                e.phase_shift = off
                break
        e.agents[0].x = (ls.x1 + ls.x2) * 0.5
        e.agents[0].y = (ls.y1 + ls.y2) * 0.5
        e.agents[0].prev_geo_dist = e.diamond_field.query(e.agents[0].x, e.agents[0].y)

    _, r_p1, d_p1, _, _ = env_p1.step([0], record_events=False)
    _, r_p2, d_p2, _, _ = env_p2.step([0], record_events=False)
    assert d_p1[0] and d_p2[0]
    assert math.isclose(float(r_p1[0] - r_p2[0]), 35.0, abs_tol=1e-4), (
        f"expected reward diff 35.0, got {r_p1[0] - r_p2[0]}"
    )


def test_generated_maps_are_playable() -> None:
    # These seeds used to leave almost no safe route
    rejected = [s for s in (1, 75, 110, 122) if not is_playable(_generate_museum(s, random.Random(s)))]
    assert rejected == [1, 75, 110, 122]
    for seed in rejected:
        museum = build_procedural_level(seed)
        assert is_playable(museum) and museum == build_procedural_level(seed)

    assert all(is_playable(build_level(level)) for level in (1, 2, 3))

    # A permanent beam across the whole museum cannot be crossed
    blocked = build_level(1)
    blocked.lasers.append(LaserSpec("wall", 450.0, 0.0, 450.0, 560.0, on_steps=10, off_steps=0))
    assert not is_playable(blocked)


def main() -> None:
    test_observation_shape_and_nearest_threats()
    test_load_random_map_deterministic_and_keeps_episode()
    test_reward_weights_affect_rewards()
    test_generated_maps_are_playable()
    print("OK")


if __name__ == "__main__":
    main()
