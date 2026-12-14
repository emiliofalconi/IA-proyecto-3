"""Minimal assertion-based tests for time-budgeted simulation slices."""

from __future__ import annotations

import time

import torch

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


def main() -> None:
    _warmup_torch()
    test_burst_5_episodes()
    test_3x_step_limit()
    test_3x_early_step_event_preserved()
    print("OK")


if __name__ == "__main__":
    main()
