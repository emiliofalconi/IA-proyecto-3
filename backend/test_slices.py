"""Minimal assertion-based tests for time-budgeted simulation slices."""

from __future__ import annotations

import asyncio
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import server
from .server import SimulationController


def _warmup_torch() -> None:
    # Trigger one-time PyTorch CPU autograd/Adam kernel initialization before timing slices
    net = torch.nn.Linear(4, 2)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    net(torch.zeros(2, 4)).sum().backward()
    opt.step()


def test_burst_5_episodes() -> None:
    ctrl = SimulationController()
    ctrl.agent.eval_mode = True

    ctrl._burst_running = True
    ctrl._burst_target = 5
    ctrl._burst_done = 0
    ctrl._burst_was_eval = ctrl.agent.eval_mode
    ctrl.agent.eval_mode = False

    collected = []
    max_slice_dt = 0.0
    for _ in range(500):
        if not ctrl._burst_running:
            break
        t0 = time.perf_counter()
        new_eps, events = ctrl._run_slice()
        dt = time.perf_counter() - t0
        max_slice_dt = max(max_slice_dt, dt)
        assert dt <= 0.15, f"slice took {dt:.3f}s (> 0.15s)"
        assert events == [], f"expected no events during fast slice, got {events}"
        collected.extend(new_eps)

    assert not ctrl._burst_running, "burst did not finish within iteration limit"
    assert ctrl._burst_done == 5, f"expected burst_done == 5, got {ctrl._burst_done}"
    assert len(collected) == 5, f"expected 5 episodes, got {len(collected)}"
    assert ctrl.agent.eval_mode is True, "eval_mode was not restored after burst"


def test_3x_step_limit() -> None:
    ctrl = SimulationController()
    ctrl.speed = "3x"

    calls = 0
    orig_step = ctrl._run_one_sim_step

    def counted_step(record_events: bool = True):
        nonlocal calls
        calls += 1
        return orig_step(record_events=record_events)

    ctrl._run_one_sim_step = counted_step  # type: ignore[method-assign]
    ctrl._run_slice()
    assert 1 <= calls <= 3, f"expected 1..3 steps at 3x, got {calls}"


def test_3x_early_step_event_preserved() -> None:
    ctrl = SimulationController()
    ctrl.speed = "3x"

    step_idx = 0
    fake_event = {"type": "diamond", "x": 10.0, "y": 20.0, "agent_id": 0, "human": False}

    def fake_sim_step(record_events: bool = True):
        nonlocal step_idx
        step_idx += 1
        if step_idx == 1:
            ctrl.env.events = [fake_event] if record_events else []
        else:
            ctrl.env.events = []
        return None

    ctrl._run_one_sim_step = fake_sim_step  # type: ignore[method-assign]
    _, events = ctrl._run_slice()
    assert fake_event in events, f"early step event lost at 3x: {events}"

    payload = ctrl.build_frame_payload(events=events)
    assert payload["render"]["events"] == events


def test_set_max_steps() -> None:
    ctrl = SimulationController()
    for sent, expected in ((340, 340), (5, 300), (99999, 2000), (320, 320)):
        asyncio.run(ctrl.handle_command(None, {"cmd": "set_max_steps", "value": sent}))  # type: ignore[arg-type]
        assert ctrl.env.max_steps == expected
    asyncio.run(ctrl.handle_command(None, {"cmd": "set_level", "level": 2}))  # type: ignore[arg-type]
    assert ctrl.env.max_steps == 320, "round length must survive a map change"

    env = ctrl.env
    env.guards, env.cameras, env.map.lasers = [], [], []
    done, steps = False, 0
    while not done:
        _, _, _, done, _ = env.step([0] * env.num_agents, record_events=False)
        steps += 1
    assert steps == 320, f"round lasted {steps} steps"


def test_varied_maps() -> None:
    ctrl = SimulationController()
    ctrl._map_rng = random.Random(42)
    asyncio.run(ctrl.handle_command(None, {"cmd": "varied_maps", "value": True}))  # type: ignore[arg-type]
    assert ctrl.varied_maps is True
    assert ctrl.build_frame_payload()["control"]["varied_maps"] is True

    seen_maps = {(ctrl.env.level_id, ctrl.env.seed)}
    prev_buf = ctrl.agent.replay.size
    episodes_done = 0
    for _ in range(3000):
        rec = ctrl._run_one_sim_step(record_events=False)
        assert ctrl.agent.replay.size >= prev_buf, (
            f"replay buffer shrank from {prev_buf} to {ctrl.agent.replay.size}"
        )
        prev_buf = ctrl.agent.replay.size
        if rec is not None:
            episodes_done += 1
            seen_maps.add((ctrl.env.level_id, ctrl.env.seed))
            if episodes_done >= 3:
                break

    assert episodes_done == 3, f"expected 3 episodes, got {episodes_done}"
    assert len(seen_maps) >= 2, f"expected map to change across episodes, saw {seen_maps}"
    assert ctrl.agent.replay.size > 0, "expected replay buffer to retain transitions"

    asyncio.run(ctrl.handle_command(None, {"cmd": "set_level", "level": 1}))  # type: ignore[arg-type]
    assert ctrl.varied_maps is False


def test_incompatible_checkpoint() -> None:
    orig_models_dir = server.MODELS_DIR
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        server.MODELS_DIR = tmp_path
        try:
            bad_ckpt = tmp_path / "bad_24.pt"
            torch.save(
                {
                    "state_dim": 24,
                    "online_net": {"fc1.weight": torch.zeros(128, 24)},
                    "target_net": {"fc1.weight": torch.zeros(128, 24)},
                },
                bad_ckpt,
            )

            ctrl = SimulationController()
            ctrl.varied_maps = True
            ctrl.env.episode = 7
            ctrl.total_escapes = 3
            ctrl.best_escape_rate = 25.0
            ctrl.history = [{"episode": 7, "escape_rate": 25.0}]
            weight_before = ctrl.agent.online_net.fc1.weight.detach().clone()

            sent_payloads = []

            async def capture_broadcast(payload):
                sent_payloads.append(payload)

            ctrl.broadcast = capture_broadcast  # type: ignore[method-assign]
            asyncio.run(ctrl.handle_command(None, {"cmd": "load_model", "name": "bad_24.pt"}))  # type: ignore[arg-type]

            assert sent_payloads, "expected broadcast payload with error toast"
            toast = sent_payloads[-1].get("toast", "")
            assert "incompatible" in toast.lower() or "no se pudo cargar" in toast.lower(), (
                f"expected Spanish error toast, got {toast!r}"
            )
            assert ctrl.varied_maps is True, "varied_maps changed after failed load"
            assert ctrl.env.episode == 7, "episode changed after failed load"
            assert ctrl.total_escapes == 3, "totals changed after failed load"
            assert ctrl.best_escape_rate == 25.0, "best_escape_rate changed after failed load"
            assert ctrl.history == [{"episode": 7, "escape_rate": 25.0}], "history changed after failed load"
            assert torch.equal(ctrl.agent.online_net.fc1.weight, weight_before), (
                "network weights changed after failed load"
            )
        finally:
            server.MODELS_DIR = orig_models_dir


def test_best_model_saving() -> None:
    orig_models_dir = server.MODELS_DIR
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        server.MODELS_DIR = tmp_path
        try:
            ctrl = SimulationController()
            n = ctrl.env.num_agents
            zeros_obs = np.zeros_like(ctrl.obs)
            zeros_rew = np.zeros(n, dtype=np.float32)
            all_done = np.ones(n, dtype=np.bool_)
            ep_idx = 0
            next_rate = 0.0

            def fake_step(actions, explores=None, record_events=True):
                nonlocal ep_idx
                ep_idx += 1
                ctrl.env.episode = ep_idx
                info = {
                    "episode": ep_idx,
                    "mean_reward": 10.0,
                    "best_reward": 20.0,
                    "diamond_rate": 50.0,
                    "escape_rate": next_rate,
                    "diamonds": 1,
                    "escapes": 1 if next_rate > 0 else 0,
                    "eliminations": 0,
                    "steps": 10,
                }
                return zeros_obs.copy(), zeros_rew, all_done, True, info

            ctrl.env.step = fake_step  # type: ignore[method-assign]
            ctrl.env.reset = lambda: zeros_obs.copy()  # type: ignore[method-assign]

            best_path = tmp_path / "mejor_sesion.pt"

            # Eval episodes must not fill the training window or save
            ctrl.agent.eval_mode = True
            next_rate = 100.0
            for _ in range(10):
                ctrl._run_one_sim_step(record_events=False)
            assert ctrl.best_window is None
            assert not best_path.exists()

            # First 9 training episodes: window not full yet
            ctrl.agent.eval_mode = False
            next_rate = 50.0
            for _ in range(9):
                ctrl._run_one_sim_step(record_events=False)
            assert ctrl.best_window is None
            assert not best_path.exists()

            # 10th training episode: window full, mean 50.0 > 0 -> saves mejor_sesion.pt
            ctrl._run_one_sim_step(record_events=False)
            assert ctrl.best_window == 50.0, f"expected 50.0, got {ctrl.best_window}"
            assert best_path.exists(), "expected mejor_sesion.pt to be saved"
            assert ctrl.build_frame_payload()["totals"]["best_window"] == 50.0

            # 11th training episode at 80.0 raises rolling mean to 53.0
            next_rate = 80.0
            ctrl._run_one_sim_step(record_events=False)
            assert ctrl.best_window == 53.0, f"expected 53.0, got {ctrl.best_window}"

            # Reset brain clears window and best_window
            asyncio.run(ctrl.handle_command(None, {"cmd": "reset_brain"}))  # type: ignore[arg-type]
            assert ctrl.best_window is None
            assert len(ctrl._escape_window) == 0
        finally:
            server.MODELS_DIR = orig_models_dir


def main() -> None:
    _warmup_torch()
    test_burst_5_episodes()
    test_3x_step_limit()
    test_set_max_steps()
    test_3x_early_step_event_preserved()
    test_varied_maps()
    test_incompatible_checkpoint()
    test_best_model_saving()
    print("OK")


if __name__ == "__main__":
    main()
