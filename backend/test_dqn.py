"""Minimal assertion-based tests for ReplayBuffer and DoubleDuelingDQNAgent."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import torch

from .dqn import GUIDED_TOP_K, REHEARSAL_PER_MAP, DoubleDuelingDQNAgent, ReplayBuffer
from .env import MuseumHeistEnv
from .practice import MapPractice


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
    assert agent.train_step(updates=1) is not None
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


def test_guided_and_hold_exploration() -> None:
    np.random.seed(7)
    torch.manual_seed(7)

    # Guided exploration with low epsilon picks mostly from top-K Q actions
    agent = DoubleDuelingDQNAgent(state_dim=4, action_dim=9, guided=True, hold_explore=False)
    obs = np.random.randn(6, 4).astype(np.float32)
    alive = np.ones(6, dtype=np.bool_)
    with torch.no_grad():
        q5 = agent.online_net(torch.from_numpy(obs)).cpu().numpy()[5]
    top_k = set(np.argsort(q5)[-GUIDED_TOP_K:].tolist())

    exp_total = 0
    in_top_k = 0
    for _ in range(4000):
        actions, explores = agent.select_actions(obs, alive, epsilon=0.05)
        if explores[5]:
            exp_total += 1
            if actions[5] in top_k:
                in_top_k += 1
    assert exp_total > 100, f"too few exploratory samples: {exp_total}"
    assert in_top_k / exp_total > 0.80, f"expected mostly top-{GUIDED_TOP_K}, got {in_top_k}/{exp_total}"

    # Held exploration maintains expected total exploratory fraction and clears on death
    hold_agent = DoubleDuelingDQNAgent(state_dim=4, action_dim=9, guided=True, hold_explore=True)
    hold_agent.epsilon = 0.30
    expected_eps = 0.30 * (0.6 + 0.75 * (3 / 5))
    exp_steps = 0
    steps = 5000
    for _ in range(steps):
        _, explores = hold_agent.select_actions(obs, alive)
        exp_steps += int(explores[3])
    frac = exp_steps / steps
    assert abs(frac - expected_eps) <= 0.03, f"held explore frac {frac:.3f} != {expected_eps:.3f}"

    hold_agent._held[2] = (4, 2)
    dead_mask = alive.copy()
    dead_mask[2] = False
    hold_agent.select_actions(obs, dead_mask)
    assert 2 not in hold_agent._held, "dead agent entry was not removed from _held"

    # eval_mode keeps agent 0 strictly greedy
    hold_agent.eval_mode = True
    with torch.no_grad():
        greedy_0 = int(np.argmax(hold_agent.online_net(torch.from_numpy(obs)).cpu().numpy()[0]))
    for _ in range(200):
        actions, explores = hold_agent.select_actions(obs, alive)
        assert actions[0] == greedy_0 and not explores[0]


def test_save_load_memories() -> None:
    np.random.seed(11)
    torch.manual_seed(11)
    src = DoubleDuelingDQNAgent(state_dim=4, action_dim=3, batch_size=32, buffer_capacity=2048, n_step=1)

    src.on_map_changed((1, None))
    for _ in range(150):
        s = np.random.randn(4, 4).astype(np.float32)
        src.store_transitions(
            s, [0, 1, 2, 0], np.ones(4, dtype=np.float32), s + 0.5,
            np.zeros(4, dtype=np.bool_), np.ones(4, dtype=np.bool_),
        )
    assert src.train_step(updates=1) is not None

    src.on_map_changed((2, None))
    s2 = (np.arange(40 * 4, dtype=np.float32).reshape(40, 4) - 20.0) * 0.25
    src.store_transitions(
        s2, [i % 3 for i in range(40)], np.full(40, 2.5, dtype=np.float32), s2 + 1.0,
        np.array([i == 39 for i in range(40)], dtype=np.bool_), np.ones(40, dtype=np.bool_),
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "with_mem.pt")
        legacy_path = os.path.join(tmpdir, "no_mem.pt")
        bad_path = os.path.join(tmpdir, "bad_dim.pt")
        src.save(ckpt_path)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert set(ckpt["memories"].keys()) == {(1, None), (2, None)}
        mem2 = ckpt["memories"][(2, None)]
        assert mem2["states"].dtype == torch.float16 and mem2["next_states"].dtype == torch.float16
        assert mem2["actions"].dtype == torch.int8 and mem2["rewards"].dtype == torch.float32

        dst = DoubleDuelingDQNAgent(state_dim=4, action_dim=3, batch_size=32, buffer_capacity=2048, n_step=1)
        dst.on_map_changed("stale")
        dst.store_transitions(
            np.zeros((2, 4), dtype=np.float32), [0, 1], np.zeros(2), np.zeros((2, 4), dtype=np.float32),
            np.zeros(2, dtype=np.bool_), np.ones(2, dtype=np.bool_),
        )
        dst.load(ckpt_path)
        assert dst.replay.size == 0 and dst.map_key is None
        assert set(dst.rehearsal.keys()) == {(1, None), (2, None)}
        assert dst.rehearsal[(1, None)].size == 600
        assert dst.rehearsal[(1, None)].capacity == REHEARSAL_PER_MAP
        assert dst.rehearsal[(2, None)].size == 40
        assert np.allclose(dst.rehearsal[(2, None)].states[:40].mean(), s2.mean(), atol=1e-2)
        assert np.allclose(dst.rehearsal[(2, None)].rewards[:40], 2.5)

        # Legacy .pt without "memories" still loads and clears old memories
        ckpt.pop("memories")
        torch.save(ckpt, legacy_path)
        dst.load(legacy_path)
        assert dst.replay.size == 0 and dst.rehearsal == {} and dst.map_key is None

        # Restore a memory, then verify mismatched state_dim fails before clearing it
        dst.load(ckpt_path)
        DoubleDuelingDQNAgent(state_dim=6, action_dim=3, buffer_capacity=64).save(bad_path)
        raised = False
        try:
            dst.load(bad_path)
        except ValueError:
            raised = True
        assert raised, "expected ValueError for mismatched state_dim"
        assert set(dst.rehearsal.keys()) == {(1, None), (2, None)}


def test_map_practice() -> None:
    np.random.seed(5)
    torch.manual_seed(5)
    agent = DoubleDuelingDQNAgent(buffer_capacity=4096)
    env = MuseumHeistEnv(level_id=1, num_agents=12)
    obs = env.get_observations()
    agent.on_map_changed((1, None), refresh_exploration=False)

    for _ in range(55):
        alive = np.array([a.alive for a in env.agents], dtype=np.bool_)
        actions, explores = agent.select_actions(obs, alive)
        next_obs, rewards, dones, ep_done, _ = env.step(actions, explores=explores, record_events=False)
        agent.store_transitions(obs, actions, rewards, next_obs, dones, alive)
        obs = env.reset() if ep_done else next_obs
    assert agent.train_step(updates=1) is not None

    agent.on_map_changed((2, None), refresh_exploration=False)
    lvl1_before = agent.rehearsal[(1, None)].size
    replay_before = agent.replay.size
    total_before = agent.total_transitions
    train_before = agent.train_steps

    practice = MapPractice()
    agent.eval_mode = True
    for _ in range(30):
        practice.step(agent)
    assert agent.rehearsal[(1, None)].size == lvl1_before
    assert agent.replay.size == replay_before
    assert agent.total_transitions == total_before
    assert agent.train_steps == train_before

    agent.eval_mode = False
    for _ in range(60):
        practice.step(agent)
    assert agent.rehearsal[(1, None)].size > lvl1_before
    assert agent.replay.size == replay_before
    assert agent.total_transitions == total_before
    assert agent.train_steps == train_before


def main() -> None:
    test_n_step_5_step_episode()
    test_n_step_1_matches_plain_transitions()
    test_ring_wrap_around()
    test_prioritized_sampling()
    test_load_rejects_wrong_state_dim()
    test_train_step_both_modes()
    test_rehearsal_across_maps()
    test_guided_and_hold_exploration()
    test_save_load_memories()
    test_map_practice()
    print("OK")


if __name__ == "__main__":
    main()
