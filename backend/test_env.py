"""Minimal assertion-based tests for MuseumHeistEnv 40-dim state and config."""

from __future__ import annotations

import math
import random

import numpy as np

from .env import MuseumHeistEnv, STATE_DIM
from .maps import dist_point_to_segment


def _bruteforce_second_threats(env: MuseumHeistEnv, x: float, y: float) -> np.ndarray:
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

    expected = np.zeros(8, dtype=np.float32)
    if len(lasers) >= 2 and lasers[1][0] <= 240.0:
        _, dx, dy, state, phase = lasers[1]
        expected[0] = max(-1.0, min(1.0, dx / 220.0))
        expected[1] = max(-1.0, min(1.0, dy / 220.0))
        expected[2] = state
        expected[3] = phase
    else:
        expected[2] = -0.5

    if len(watchers) >= 2 and watchers[1][0] <= 260.0:
        _, dx, dy, fx, fy = watchers[1]
        expected[4] = max(-1.0, min(1.0, dx / 250.0))
        expected[5] = max(-1.0, min(1.0, dy / 250.0))
        expected[6] = fx
        expected[7] = fy

    return expected


def test_observation_shape_and_second_threats() -> None:
    assert STATE_DIM == 40
    env = MuseumHeistEnv(level_id=3, num_agents=5)
    obs = env.get_observations()
    assert obs.shape == (5, 40), f"expected (5, 40), got {obs.shape}"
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
        expected = _bruteforce_second_threats(env, px, py)
        assert np.allclose(got[32:40], expected, atol=1e-6), (
            f"pos {(px, py)}: got {got[32:40].tolist()} != expected {expected.tolist()}"
        )


def test_second_threats_false_matches_first_32() -> None:
    random.seed(12345)
    env_on = MuseumHeistEnv(level_id=3, num_agents=6, second_threats=True)
    obs_on = env_on.get_observations()

    random.seed(12345)
    env_off = MuseumHeistEnv(level_id=3, num_agents=6, second_threats=False)
    obs_off = env_off.get_observations()

    assert obs_on.shape == (6, 40)
    assert obs_off.shape == (6, 40)
    assert np.array_equal(obs_on[:, :32], obs_off[:, :32]), "indices 0..31 differ when second_threats=False"
    assert np.all(obs_off[:, 32:40] == 0.0), f"expected zeros in 32..39, got {obs_off[:, 32:40]}"

    actions = [1, 2, 3, 4, 5, 6]
    next_on, r_on, d_on, ep_on, _ = env_on.step(actions, record_events=False)
    next_off, r_off, d_off, ep_off, _ = env_off.step(actions, record_events=False)
    assert np.array_equal(next_on[:, :32], next_off[:, :32])
    assert np.all(next_off[:, 32:40] == 0.0)
    assert np.array_equal(r_on, r_off)
    assert np.array_equal(d_on, d_off)
    assert ep_on == ep_off


def test_single_watcher_gives_zeros() -> None:
    env = MuseumHeistEnv(level_id=1, num_agents=1)
    env.guards = []
    assert len(env.cameras) == 1
    cam = env.cameras[0]
    env.agents[0].x = cam.spec.x
    env.agents[0].y = cam.spec.y
    obs = env.get_observations()[0]
    assert np.all(obs[36:40] == 0.0), f"expected zeros for missing second watcher, got {obs[36:40]}"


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


def main() -> None:
    test_observation_shape_and_second_threats()
    test_second_threats_false_matches_first_32()
    test_single_watcher_gives_zeros()
    test_load_random_map_deterministic_and_keeps_episode()
    test_reward_weights_affect_rewards()
    print("OK")


if __name__ == "__main__":
    main()
