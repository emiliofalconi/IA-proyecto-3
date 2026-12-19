"""Minimal assertion-based tests for ReplayBuffer and DoubleDuelingDQNAgent."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import torch

from .dqn import DoubleDuelingDQNAgent, ReplayBuffer


def test_n_step_5_step_episode() -> None:
    gamma = 0.9
    agent = DoubleDuelingDQNAgent(state_dim=4, action_dim=3, gamma=gamma, n_step=3, buffer_capacity=64)

    rewards_seq = [1.0, 2.0, 3.0, 4.0, 5.0]
    actions_seq = [0, 1, 2, 1, 0]
    obs_buf = np.zeros((1, 4), dtype=np.float32)
    next_buf = np.zeros((1, 4), dtype=np.float32)

    for t in range(5):
        obs_buf[0] = float(t)
        next_buf[0] = float(t + 1)
        agent.store_transitions(
            obs_buf,
            [actions_seq[t]],
            np.array([rewards_seq[t]], dtype=np.float32),
            next_buf,
            np.array([t == 4], dtype=np.bool_),
            np.array([True], dtype=np.bool_),
        )
        # Mutate caller buffers to verify states were copied
        obs_buf.fill(-99.0)
        next_buf.fill(-99.0)

    buf = agent.replay
    assert buf.size == 5, f"expected 5 transitions, got {buf.size}"
    assert agent.total_transitions == 5, f"expected total_transitions=5, got {agent.total_transitions}"

    expected = [
        # (state_val, action, return, next_state_val, done, discount)
        (0.0, 0, 1.0 + gamma * 2.0 + (gamma**2) * 3.0, 3.0, 0.0, gamma**3),
        (1.0, 1, 2.0 + gamma * 3.0 + (gamma**2) * 4.0, 4.0, 0.0, gamma**3),
        (2.0, 2, 3.0 + gamma * 4.0 + (gamma**2) * 5.0, 5.0, 1.0, gamma**3),
        (3.0, 1, 4.0 + gamma * 5.0, 5.0, 1.0, gamma**2),
        (4.0, 0, 5.0, 5.0, 1.0, gamma**1),
    ]
    for i, (sv, act, ret, nsv, done, disc) in enumerate(expected):
        assert np.allclose(buf.states[i], sv), f"row {i} state mismatch: {buf.states[i]}"
        assert int(buf.actions[i]) == act, f"row {i} action mismatch: {buf.actions[i]}"
        assert np.isclose(buf.rewards[i], ret, atol=1e-5), f"row {i} reward {buf.rewards[i]} != {ret}"
        assert np.allclose(buf.next_states[i], nsv), f"row {i} next_state mismatch: {buf.next_states[i]}"
        assert buf.dones[i] == done, f"row {i} done {buf.dones[i]} != {done}"
        assert np.isclose(buf.discounts[i], disc, atol=1e-6), f"row {i} discount {buf.discounts[i]} != {disc}"


def test_n_step_1_matches_plain_transitions() -> None:
    gamma = 0.95
    agent = DoubleDuelingDQNAgent(state_dim=3, action_dim=4, gamma=gamma, n_step=1, buffer_capacity=32)

    s = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float32)
    ns = s + 10.0
    a = [2, 0, 3]
    r = np.array([0.5, -1.0, 2.5], dtype=np.float32)
    d = np.array([False, True, False], dtype=np.bool_)
    alive = np.array([True, True, False], dtype=np.bool_)

    agent.store_transitions(s, a, r, ns, d, alive)
    buf = agent.replay
    assert buf.size == 2, f"expected 2 transitions, got {buf.size}"
    assert np.allclose(buf.states[:2], s[:2])
    assert np.array_equal(buf.actions[:2], np.array([2, 0], dtype=np.int64))
    assert np.allclose(buf.rewards[:2], r[:2])
    assert np.allclose(buf.next_states[:2], ns[:2])
    assert np.allclose(buf.dones[:2], np.array([0.0, 1.0], dtype=np.float32))
    assert np.allclose(buf.discounts[:2], np.array([gamma, gamma], dtype=np.float32))


def test_ring_wrap_around() -> None:
    buf = ReplayBuffer(capacity=5, state_dim=2, prioritized=True)
    # Push 3 rows -> indices 0, 1, 2
    s1 = np.array([[0, 0], [1, 1], [2, 2]], dtype=np.float32)
    buf.push_batch(
        s1,
        np.array([0, 1, 2], dtype=np.int64),
        np.array([0.0, 1.0, 2.0], dtype=np.float32),
        s1 + 1,
        np.array([0, 0, 0], dtype=np.float32),
        np.ones(3, dtype=np.bool_),
        np.array([0.9, 0.9, 0.9], dtype=np.float32),
    )
    assert buf.size == 3 and buf.ptr == 3

    # Push 4 more rows -> wraps around to indices 3, 4, 0, 1
    s2 = np.array([[3, 3], [4, 4], [5, 5], [6, 6]], dtype=np.float32)
    buf.push_batch(
        s2,
        np.array([3, 4, 5, 6], dtype=np.int64),
        np.array([3.0, 4.0, 5.0, 6.0], dtype=np.float32),
        s2 + 1,
        np.array([0, 1, 0, 1], dtype=np.float32),
        np.ones(4, dtype=np.bool_),
        np.array([0.8, 0.7, 0.6, 0.5], dtype=np.float32),
    )
    assert buf.size == 5 and buf.ptr == 2
    assert np.array_equal(buf.actions, np.array([5, 6, 2, 3, 4], dtype=np.int64))
    assert np.allclose(buf.rewards, np.array([5.0, 6.0, 2.0, 3.0, 4.0], dtype=np.float32))
    assert np.allclose(buf.discounts, np.array([0.6, 0.5, 0.9, 0.8, 0.7], dtype=np.float32))
    assert np.allclose(buf.priorities, np.ones(5, dtype=np.float64))

    buf.clear()
    assert buf.size == 0 and buf.ptr == 0 and buf.max_priority == 1.0


def test_prioritized_sampling() -> None:
    np.random.seed(42)
    n = 10
    buf = ReplayBuffer(capacity=n, state_dim=2, prioritized=True, alpha=0.6)
    s = np.arange(n * 2, dtype=np.float32).reshape(n, 2)
    buf.push_batch(
        s,
        np.arange(n, dtype=np.int64),
        np.zeros(n, dtype=np.float32),
        s + 1,
        np.zeros(n, dtype=np.float32),
        np.ones(n, dtype=np.bool_),
        np.full(n, 0.9, dtype=np.float32),
    )

    # Give row 7 a huge TD error and all other rows near-zero TD error
    td = np.full(n, 1e-4, dtype=np.float64)
    td[7] = 50.0
    buf.update_priorities(np.arange(n), td)

    _, _, _, _, _, _, idxs, weights = buf.sample(2000, beta=0.5)
    hits_7 = int(np.sum(idxs == 7))
    assert hits_7 > 1500, f"expected high-priority row 7 to dominate samples, got {hits_7}/2000"
    assert weights.dtype == np.float32
    assert np.all(weights > 0.0) and np.all(weights <= 1.0 + 1e-6), f"invalid weights range: {weights.min()}..{weights.max()}"


def test_load_rejects_wrong_state_dim() -> None:
    src = DoubleDuelingDQNAgent(state_dim=6, action_dim=3, buffer_capacity=64)
    dst = DoubleDuelingDQNAgent(state_dim=10, action_dim=3, buffer_capacity=64)
    dst.epsilon = 0.42
    before_weights = {k: v.clone() for k, v in dst.online_net.state_dict().items()}

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "wrong_dim.pt")
        src.save(ckpt_path)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ckpt.get("state_dim") == 6

        raised = False
        try:
            dst.load(ckpt_path)
        except ValueError:
            raised = True
        assert raised, "expected ValueError when loading checkpoint with mismatched state_dim"

    assert dst.epsilon == 0.42, "agent state was modified after failed load"
    for k, v in dst.online_net.state_dict().items():
        assert torch.equal(v, before_weights[k]), f"weight {k} changed after failed load"


def test_train_step_both_modes() -> None:
    np.random.seed(0)
    torch.manual_seed(0)
    for prioritized in (False, True):
        agent = DoubleDuelingDQNAgent(
            state_dim=4,
            action_dim=3,
            batch_size=32,
            buffer_capacity=2048,
            n_step=3,
            prioritized=prioritized,
        )
        # Fill > 512 transitions
        for step in range(200):
            s = np.random.randn(4, 4).astype(np.float32)
            ns = np.random.randn(4, 4).astype(np.float32)
            a = [step % 3] * 4
            r = np.random.randn(4).astype(np.float32)
            d = np.array([step % 15 == 14] * 4, dtype=np.bool_)
            alive = np.ones(4, dtype=np.bool_)
            agent.store_transitions(s, a, r, ns, d, alive)

        before = agent.online_net.fc1.weight.detach().clone()
        loss = agent.train_step(updates=2)
        after = agent.online_net.fc1.weight.detach().clone()

        assert loss is not None and np.isfinite(loss), f"invalid loss in prioritized={prioritized}: {loss}"
        assert not torch.equal(before, after), f"weights did not change in prioritized={prioritized}"
        assert agent.train_steps == 2


def test_rehearsal_across_maps() -> None:
    np.random.seed(0)
    torch.manual_seed(0)
    agent = DoubleDuelingDQNAgent(state_dim=4, action_dim=3, batch_size=32, buffer_capacity=2048, n_step=1)

    def fill(mark: float, steps: int = 200) -> None:
        for _ in range(steps):
            s = np.full((4, 4), mark, dtype=np.float32)
            agent.store_transitions(s, [0] * 4, np.zeros(4), s, np.zeros(4, dtype=np.bool_), np.ones(4, dtype=np.bool_))

    agent.on_map_changed("a")
    fill(1.0)
    agent.on_map_changed("b")
    assert agent.replay.size == 0 and agent.rehearsal["a"].size == 800
    fill(2.0)
    agent.on_map_changed("c")
    fill(3.0)
    (s, *_), origin = agent._sample_batch(beta=0.5)
    marks = s[:, 0].tolist()
    assert [marks.count(m) for m in (3.0, 1.0, 2.0)] == [16, 8, 8], marks

    assert agent.train_step(updates=2) is not None
    assert agent.rehearsal["a"].priorities.min() < 1.0, "rehearsed priorities were not updated"

    agent.epsilon = 0.1
    agent.on_map_changed("a")  # back to a known map: its memory returns and exploration stays low
    assert agent.replay.size == 800 and set(agent.rehearsal) == {"b", "c"}
    assert (agent.replay.states[:800] == 1.0).all() and agent.epsilon == 0.1
    agent.on_map_changed("a")
    assert agent.replay.size == 800
    agent.on_map_changed("d")
    assert agent.epsilon == 0.35

    for i in range(12):
        fill(5.0, steps=2)
        agent.on_map_changed(i)
    assert len(agent.rehearsal) == 8
    agent.reset_brain()
    assert not agent.rehearsal and agent.replay.size == 0


def main() -> None:
    test_n_step_5_step_episode()
    test_n_step_1_matches_plain_transitions()
    test_ring_wrap_around()
    test_prioritized_sampling()
    test_load_rejects_wrong_state_dim()
    test_train_step_both_modes()
    test_rehearsal_across_maps()
    print("OK")


if __name__ == "__main__":
    main()
