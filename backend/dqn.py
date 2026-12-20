"""
PyTorch Double Dueling Deep Q-Network (Double Dueling DQN) with
Ape-X style per-agent epsilon diversity, fast NumPy replay buffer,
Polyak soft target updates, live neural telemetry, and checkpoint I/O.
"""

from __future__ import annotations

import os
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import NUM_ACTIONS, STATE_DIM


class DuelingQNetwork(nn.Module):
    """Dueling Q-Network: Q(s,a) = V(s) + (A(s,a) - mean(A(s,.)))."""

    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = NUM_ACTIONS, hidden: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)

        self.val_fc = nn.Linear(hidden, 64)
        self.val_out = nn.Linear(64, 1)

        self.adv_fc = nn.Linear(hidden, 64)
        self.adv_out = nn.Linear(64, action_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.val_out.weight, gain=0.5)
        nn.init.orthogonal_(self.adv_out.weight, gain=0.1)

    def forward_with_internals(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h1 = F.relu(self.ln1(self.fc1(x)))
        h2 = F.relu(self.ln2(self.fc2(h1)))
        v = self.val_out(F.relu(self.val_fc(h2)))
        a = self.adv_out(F.relu(self.adv_fc(h2)))
        q = v + (a - a.mean(dim=-1, keepdim=True))
        return q, v, h1, h2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, _, _, _ = self.forward_with_internals(x)
        return q


REHEARSAL_PER_MAP = 40_000  # transitions kept from each map the agent leaves
REHEARSAL_MAPS = 8  # shortcut: only the 8 most recent maps are rehearsed, raise it if sessions visit more
SAVED_PER_MAP = 10_000
GUIDED_TOP_K = 3
EXPLORE_HOLD = (2, 5)
MIN_UNIFORM = 0.1


class ReplayBuffer:
    """Zero-allocation NumPy ring-buffer experience replay memory."""

    def __init__(
        self,
        capacity: int = 300_000,
        state_dim: int = STATE_DIM,
        prioritized: bool = True,
        alpha: float = 0.6,
    ):
        self.capacity = capacity
        self.prioritized = prioritized
        self.alpha = alpha
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.discounts = np.zeros(capacity, dtype=np.float32)
        self.priorities: Optional[np.ndarray] = (
            np.zeros(capacity, dtype=np.float64) if prioritized else None
        )
        self.max_priority: float = 1.0
        self.ptr = 0
        self.size = 0

    def push_batch(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
        mask: np.ndarray,
        discounts: Optional[np.ndarray] = None,
    ) -> int:
        """Push only transitions for agents that were alive before the step."""
        indices = np.nonzero(mask)[0]
        count = int(len(indices))
        if count == 0:
            return 0

        s = states[indices]
        a = actions[indices]
        r = rewards[indices]
        ns = next_states[indices]
        d = np.asarray(dones[indices], dtype=np.float32)
        disc = (
            np.ones(count, dtype=np.float32)
            if discounts is None
            else np.asarray(discounts[indices], dtype=np.float32)
        )

        # shortcut: one push never exceeds capacity (max 24 agents x n_step rows)
        rows = (self.ptr + np.arange(count)) % self.capacity
        self.states[rows] = s
        self.actions[rows] = a
        self.rewards[rows] = r
        self.next_states[rows] = ns
        self.dones[rows] = d
        self.discounts[rows] = disc
        if self.priorities is not None:
            self.priorities[rows] = self.max_priority

        self.ptr = (self.ptr + count) % self.capacity
        self.size = min(self.capacity, self.size + count)
        return count

    def sample(
        self, batch_size: int, beta: float = 1.0
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        if self.prioritized and self.priorities is not None:
            prios = self.priorities[: self.size]
            cdf = np.cumsum(prios)
            total = float(cdf[-1])
            if total > 0.0:
                u = np.random.random(batch_size) * total
                idxs = np.clip(np.searchsorted(cdf, u), 0, self.size - 1)
                probs = prios[idxs] / total
                weights = (self.size * probs) ** (-beta)
                max_w = float(weights.max())
                if max_w > 0.0:
                    weights = weights / max_w
                weights = weights.astype(np.float32)
            else:
                idxs = np.random.randint(0, self.size, size=batch_size)
                weights = np.ones(batch_size, dtype=np.float32)
        else:
            idxs = np.random.randint(0, self.size, size=batch_size)
            weights = np.ones(batch_size, dtype=np.float32)

        return (
            self.states[idxs],
            self.actions[idxs],
            self.rewards[idxs],
            self.next_states[idxs],
            self.dones[idxs],
            self.discounts[idxs],
            idxs,
            weights,
        )

    def update_priorities(self, idxs: np.ndarray, td_abs: np.ndarray) -> None:
        if not self.prioritized or self.priorities is None:
            return
        new_prios = (np.asarray(td_abs, dtype=np.float64) + 1e-3) ** self.alpha
        self.priorities[idxs] = new_prios
        if new_prios.size > 0:
            self.max_priority = max(self.max_priority, float(new_prios.max()))

    def sample_into(self, other: "ReplayBuffer") -> None:
        """Copy a uniform random subset (as many as fit) into `other`."""
        if self.size == 0:
            return
        idxs = np.random.permutation(self.size)[: other.capacity]
        other.push_batch(
            self.states[idxs],
            self.actions[idxs],
            self.rewards[idxs],
            self.next_states[idxs],
            self.dones[idxs],
            np.ones(len(idxs), dtype=np.bool_),
            self.discounts[idxs],
        )

    def clear(self) -> None:
        self.ptr = 0
        self.size = 0
        self.max_priority = 1.0
        if self.priorities is not None:
            self.priorities.fill(0.0)


class DoubleDuelingDQNAgent:
    """Manages PyTorch Double Dueling DQN training, inference, telemetry, and saving."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = NUM_ACTIONS,
        lr: float = 9e-4,
        gamma: float = 0.985,
        tau: float = 0.006,
        batch_size: int = 256,
        eps_start: float = 0.95,
        eps_min: float = 0.05,
        buffer_capacity: int = 300_000,
        n_step: int = 3,
        prioritized: bool = True,
        beta_start: float = 0.4,
        beta_steps: int = 30_000,
        eps_decay: float = 0.972,
        lr_anneal_steps: int = 9_000,
        guided: bool = True,
        hold_explore: bool = True,
    ):
        # For this tiny MLP, measured CPU train step is 3.6 ms vs 6.4 ms on CUDA (transfer/launch overhead)
        self.device = torch.device("cpu")
        # Keep CPU threading crisp so real-time WebSocket loop stays responsive
        torch.set_num_threads(min(4, max(1, os.cpu_count() or 2)))

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size

        self.eps_start = eps_start
        self.eps_min = eps_min
        self.epsilon = eps_start
        self.eval_mode = False

        self.buffer_capacity = buffer_capacity
        self.n_step = max(1, int(n_step))
        self.prioritized = prioritized
        self.beta_start = beta_start
        self.eps_decay = eps_decay
        self.lr_anneal_steps = lr_anneal_steps
        self.beta_steps = max(1, int(beta_steps))
        self.guided = guided
        self.hold_explore = hold_explore

        self.online_net = DuelingQNetwork(state_dim, action_dim).to(self.device)
        self.target_net = DuelingQNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=lr)
        self.replay = ReplayBuffer(
            capacity=buffer_capacity,
            state_dim=state_dim,
            prioritized=prioritized,
        )
        self._pending: List[Deque[Tuple[np.ndarray, int, float]]] = []
        self._held: Dict[int, Tuple[int, int]] = {}
        self.map_key: Any = None
        self.rehearsal: Dict[Any, ReplayBuffer] = {}

        self.train_steps: int = 0
        self._lr_steps: int = 0
        self.episodes_trained: int = 0
        self.last_loss: float = 0.0
        self.smooth_loss: float = 0.0
        self.total_transitions: int = 0

    def clear_pending(self) -> None:
        """Discard any buffered incomplete n-step transitions and held exploratory actions."""
        self._pending = []
        self._held.clear()

    def reset_brain(self) -> None:
        """Re-initialize network weights, optimizer, replay buffer, and exploration."""
        self.online_net = DuelingQNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_net = DuelingQNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=self.lr)
        self.replay.clear()
        self.rehearsal.clear()
        self.clear_pending()
        self.epsilon = self.eps_start
        self.train_steps = 0
        self._lr_steps = 0
        self.episodes_trained = 0
        self.last_loss = 0.0
        self.smooth_loss = 0.0
        self.total_transitions = 0

    def on_map_changed(self, key: Any, refresh_exploration: bool = True) -> None:
        """
        Keep a sample of the map being left so training keeps rehearsing it (avoids catastrophic
        forgetting), and recover the sample of `key` if the agent has already been there.
        """
        self.clear_pending()
        if key == self.map_key:
            return
        if self.map_key is not None and self.train_steps > 0:
            # Keep full REHEARSAL_PER_MAP capacity so background practice can append later
            kept = ReplayBuffer(REHEARSAL_PER_MAP, self.state_dim, self.prioritized, self.replay.alpha)
            self.replay.sample_into(kept)
            self.rehearsal[self.map_key] = kept
        self.replay.clear()
        self.map_key = key

        known = self.rehearsal.pop(key, None)
        if known is not None:
            known.sample_into(self.replay)
        while len(self.rehearsal) > REHEARSAL_MAPS:
            self.rehearsal.pop(next(iter(self.rehearsal)))

        # A map it already knows does not need a new burst of exploration
        if known is None and refresh_exploration and not self.eval_mode and self.train_steps > 0:
            self.epsilon = max(self.epsilon, 0.35)
            self._lr_steps = min(self._lr_steps, 3000)
            for pg in self.optimizer.param_groups:
                pg["lr"] = max(pg["lr"], self.lr * 0.65)

    def decay_epsilon(self) -> None:
        """Smooth exponential epsilon decay per completed wave/episode."""
        self.episodes_trained += 1
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

    def select_actions(
        self,
        obs: np.ndarray,
        alive_mask: np.ndarray,
        epsilon: Optional[float] = None,
        held: Optional[Dict[int, Tuple[int, int]]] = None,
    ) -> Tuple[List[int], List[bool]]:
        """
        Select actions for all parallel agents using Ape-X style per-agent epsilon diversity:
        - Agent 0 (and Agent 1 when N >= 6) act as low-epsilon elite scouts to showcase current best policy
          and seed high-reward trajectories into the shared Replay Buffer.
        - Remaining agents explore at staggered multiples around epsilon.
        """
        n = obs.shape[0]
        actions = [0] * n
        explores = [False] * n
        eps = self.epsilon if epsilon is None else float(epsilon)
        held_map = self._held if held is None else held
        hold_mean = 0.5 * (EXPLORE_HOLD[0] + EXPLORE_HOLD[1])
        top_k = min(GUIDED_TOP_K, self.action_dim)

        with torch.no_grad():
            t_obs = torch.from_numpy(obs).to(self.device)
            q_vals = self.online_net(t_obs).cpu().numpy()
        greedy_actions = np.argmax(q_vals, axis=1)

        for i in range(n):
            if not alive_mask[i]:
                actions[i] = 0
                explores[i] = False
                if not self.eval_mode:
                    held_map.pop(i, None)
                continue

            if self.eval_mode:
                # Tiny 1.5% DeepMind Atari-style tie-breaker prevents deterministic corner lock
                agent_eps = 0.0 if i == 0 else 0.015
                if np.random.random() < agent_eps:
                    actions[i] = int(np.random.randint(0, self.action_dim))
                    explores[i] = True
                else:
                    actions[i] = int(greedy_actions[i])
                    explores[i] = False
                continue

            if self.hold_explore:
                act, rem = held_map.get(i, (0, 0))
                if rem > 0:
                    actions[i] = act
                    explores[i] = True
                    if rem > 1:
                        held_map[i] = (act, rem - 1)
                    else:
                        held_map.pop(i, None)
                    continue

            if i == 0:
                # Elite scout: mostly exploits so user sees the current best learned policy immediately
                agent_eps = min(eps * 0.25, 0.08) if self.train_steps > 120 else eps * 0.65
            elif i == 1 and n >= 6:
                agent_eps = eps * 0.45
            else:
                # Staggered exploration across the squad
                spread = 0.6 + 0.75 * (i / max(1, n - 1))
                agent_eps = min(0.98, eps * spread)

            # Scale start probability so total exploratory fraction stays agent_eps under multi-step holds
            p_start = (
                agent_eps / (agent_eps + hold_mean * (1.0 - agent_eps))
                if self.hold_explore
                else agent_eps
            )
            if np.random.random() < p_start:
                if self.guided and np.random.random() >= max(MIN_UNIFORM, eps):
                    top_actions = np.argsort(q_vals[i])[-top_k:]
                    act = int(top_actions[np.random.randint(0, top_k)])
                else:
                    act = int(np.random.randint(0, self.action_dim))
                actions[i] = act
                explores[i] = True
                if self.hold_explore:
                    dur = int(np.random.randint(EXPLORE_HOLD[0], EXPLORE_HOLD[1] + 1))
                    held_map[i] = (act, dur - 1)
            else:
                actions[i] = int(greedy_actions[i])
                explores[i] = False

        return actions, explores

    def store_transitions(
        self,
        states: np.ndarray,
        actions: List[int],
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
        alive_before: np.ndarray,
        pending: Optional[List[Deque[Tuple[np.ndarray, int, float]]]] = None,
        replay: Optional[ReplayBuffer] = None,
    ) -> None:
        n_agents = states.shape[0]
        pend = self._pending if pending is None else pending
        if len(pend) != n_agents:
            pend[:] = [deque() for _ in range(n_agents)]
        buf = self.replay if replay is None else replay

        out_s: List[np.ndarray] = []
        out_a: List[int] = []
        out_r: List[float] = []
        out_ns: List[np.ndarray] = []
        out_d: List[float] = []
        out_disc: List[float] = []

        gamma = self.gamma
        n_step = self.n_step

        for i in range(n_agents):
            if not alive_before[i]:
                continue
            q = pend[i]
            q.append((states[i].copy(), int(actions[i]), float(rewards[i])))

            if dones[i]:
                ns_copy = next_states[i].copy()
                while q:
                    ret = 0.0
                    g = 1.0
                    for _, _, r_j in q:
                        ret += g * r_j
                        g *= gamma
                    s0, a0, _ = q.popleft()
                    out_s.append(s0)
                    out_a.append(a0)
                    out_r.append(ret)
                    out_ns.append(ns_copy)
                    out_d.append(1.0)
                    out_disc.append(g)
            elif len(q) >= n_step:
                ret = 0.0
                g = 1.0
                for _, _, r_j in q:
                    ret += g * r_j
                    g *= gamma
                s0, a0, _ = q.popleft()
                out_s.append(s0)
                out_a.append(a0)
                out_r.append(ret)
                out_ns.append(next_states[i].copy())
                out_d.append(0.0)
                out_disc.append(g)

        if out_s:
            m = len(out_s)
            added = buf.push_batch(
                np.asarray(out_s, dtype=np.float32),
                np.asarray(out_a, dtype=np.int64),
                np.asarray(out_r, dtype=np.float32),
                np.asarray(out_ns, dtype=np.float32),
                np.asarray(out_d, dtype=np.float32),
                np.ones(m, dtype=np.bool_),
                np.asarray(out_disc, dtype=np.float32),
            )
            if replay is None:
                self.total_transitions += added

    def _sample_batch(self, beta: float) -> Tuple[List[np.ndarray], List[Tuple[ReplayBuffer, np.ndarray]]]:
        """Half of the batch from the current map and half shared by the maps visited before."""
        old = [buf for buf in self.rehearsal.values() if buf.size > 0]
        if not old:
            *data, idxs, weights = self.replay.sample(self.batch_size, beta=beta)
            return [*data, weights], [(self.replay, idxs)]

        shares = [len(part) for part in np.array_split(np.arange(self.batch_size // 2), len(old))]
        plan = [(self.replay, self.batch_size - sum(shares)), *zip(old, shares)]
        parts, origin = [], []
        for buf, n in plan:
            if n == 0:
                continue
            *data, idxs, weights = buf.sample(n, beta=beta)
            parts.append([*data, weights])
            origin.append((buf, idxs))
        return [np.concatenate(cols) for cols in zip(*parts)], origin

    def train_step(self, updates: int = 1) -> Optional[float]:
        """Run `updates` Double Dueling DQN gradient steps with soft target updates."""
        if self.eval_mode or self.replay.size < max(self.batch_size, 512):
            return None

        loss_val = 0.0
        for _ in range(updates):
            beta = min(
                1.0,
                self.beta_start + (1.0 - self.beta_start) * (self.train_steps / self.beta_steps),
            )
            (s, a, r, ns, d, disc, weights), origin = self._sample_batch(beta)
            s_t = torch.from_numpy(s).to(self.device)
            a_t = torch.from_numpy(a).unsqueeze(1).to(self.device)
            r_t = torch.from_numpy(r).unsqueeze(1).to(self.device)
            ns_t = torch.from_numpy(ns).to(self.device)
            d_t = torch.from_numpy(d).unsqueeze(1).to(self.device)
            disc_t = torch.from_numpy(disc).unsqueeze(1).to(self.device)
            w_t = torch.from_numpy(weights).unsqueeze(1).to(self.device)

            # Current Q(s, a)
            q_pred = self.online_net(s_t).gather(1, a_t)

            # Double DQN target: argmax from online_net, evaluation from target_net
            with torch.no_grad():
                next_actions = self.online_net(ns_t).argmax(dim=1, keepdim=True)
                next_q = self.target_net(ns_t).gather(1, next_actions)
                q_target = r_t + disc_t * (1.0 - d_t) * next_q

            elem_loss = F.smooth_l1_loss(q_pred, q_target, reduction="none")
            loss = (w_t * elem_loss).mean()

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), 5.0)
            self.optimizer.step()

            if self.prioritized:
                td_abs = (q_pred.detach() - q_target).abs().squeeze(1).cpu().numpy()
                start = 0
                for buf, idxs in origin:
                    buf.update_priorities(idxs, td_abs[start : start + len(idxs)])
                    start += len(idxs)

            # Soft target network update (Polyak averaging)
            with torch.no_grad():
                for tp, op in zip(self.target_net.parameters(), self.online_net.parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(op.data, alpha=self.tau)

            loss_val = float(loss.item())
            self.train_steps += 1
            self._lr_steps += 1
            # Smoothly anneal learning rate from lr down to 0.25*lr for rock-solid late stability
            if self._lr_steps % 250 == 0:
                decay = max(0.25, 1.0 - (self._lr_steps / self.lr_anneal_steps) * 0.75)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = self.lr * decay
            self.last_loss = loss_val
            self.smooth_loss = (
                loss_val if self.smooth_loss == 0.0 else (0.95 * self.smooth_loss + 0.05 * loss_val)
            )

        return loss_val

    def inspect_state(self, state_vec: np.ndarray) -> Dict[str, Any]:
        """Extract live Q-values, state value V(s), and compact layer activations for UI visualizer."""
        with torch.no_grad():
            t = torch.from_numpy(state_vec).unsqueeze(0).to(self.device)
            q, v, h1, h2 = self.online_net.forward_with_internals(t)
            q_list = [round(float(x), 2) for x in q.squeeze(0).cpu().numpy()]
            v_val = round(float(v.item()), 2)

            # Downsample 128-unit hidden layers into 10 representative nodes each for live neural viz
            h1_np = h1.squeeze(0).cpu().numpy()[:120].reshape(10, 12).mean(axis=1)
            h2_np = h2.squeeze(0).cpu().numpy()[:120].reshape(10, 12).mean(axis=1)
            # Normalize nicely into [0, 1] for glow intensity
            h1_norm = [round(float(min(1.0, max(0.0, x / 2.2))), 2) for x in h1_np]
            h2_norm = [round(float(min(1.0, max(0.0, x / 2.2))), 2) for x in h2_np]

            # Compact 10-node input sensor summary:
            # [flow_x, flow_y, has_diamond, wall_N, wall_E, danger_N, danger_E, laser_state, guard_prox, danger_soon]
            s = state_vec
            in_summary = [
                round(float(abs(s[0])), 2),
                round(float(abs(s[1])), 2),
                round(float(s[3]), 2),
                round(float(1.0 - np.min(s[6:14])), 2),
                round(float(np.max(s[14:22])), 2),
                round(float(max(0.0, s[24])), 2),
                round(float(s[25]), 2),
                round(float(1.0 - min(1.0, np.hypot(s[26], s[27]))), 2),
                round(float(s[30]), 2),
                round(float(s[31]), 2),
            ]

        return {
            "q_values": q_list,
            "state_value": v_val,
            "best_action": int(np.argmax(q_list)),
            "layers": {
                "input": in_summary,
                "h1": h1_norm,
                "h2": h2_norm,
            },
        }

    def get_stats(self) -> Dict[str, Any]:
        return {
            "epsilon": round(float(self.epsilon), 4),
            "loss": round(float(self.smooth_loss), 4),
            "train_steps": self.train_steps,
            "buffer_size": self.replay.size,
            "buffer_capacity": self.replay.capacity,
            "eval_mode": self.eval_mode,
            "device": str(self.device),
            "total_params": sum(p.numel() for p in self.online_net.parameters()),
        }

    @staticmethod
    def _pack_memories(buf: ReplayBuffer) -> Dict[str, torch.Tensor]:
        idxs = np.random.permutation(buf.size)[:SAVED_PER_MAP]
        return {
            "states": torch.from_numpy(buf.states[idxs].astype(np.float16)),
            "actions": torch.from_numpy(buf.actions[idxs].astype(np.int8)),
            "rewards": torch.from_numpy(buf.rewards[idxs].astype(np.float32)),
            "next_states": torch.from_numpy(buf.next_states[idxs].astype(np.float16)),
            "dones": torch.from_numpy(buf.dones[idxs].astype(np.float32)),
            "discounts": torch.from_numpy(buf.discounts[idxs].astype(np.float32)),
        }

    def save(self, path: str, extra: Optional[Dict[str, Any]] = None) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        memories: Dict[Any, Dict[str, torch.Tensor]] = {
            k: self._pack_memories(buf) for k, buf in self.rehearsal.items() if buf.size > 0
        }
        if self.map_key is not None and self.replay.size > 0:
            memories[self.map_key] = self._pack_memories(self.replay)
        payload = {
            "state_dim": self.state_dim,
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "train_steps": self.train_steps,
            "episodes_trained": self.episodes_trained,
            "smooth_loss": self.smooth_loss,
            "memories": memories,
            "extra": extra or {},
        }
        torch.save(payload, path)

    def load(self, path: str) -> Dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        online_sd = ckpt.get("online_net", {})
        fc1_w = online_sd.get("fc1.weight")
        bad_dim = fc1_w.shape[1] if fc1_w is not None else ckpt.get("state_dim")
        if bad_dim is not None and int(bad_dim) != self.state_dim:
            raise ValueError(
                f"Modelo incompatible: el checkpoint espera state_dim={bad_dim}, "
                f"pero el agente actual usa state_dim={self.state_dim}."
            )
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        if "optimizer" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer"])
            except Exception:
                pass
        self.epsilon = float(ckpt.get("epsilon", self.eps_min))
        self.train_steps = int(ckpt.get("train_steps", 0))
        self.episodes_trained = int(ckpt.get("episodes_trained", 0))
        self.smooth_loss = float(ckpt.get("smooth_loss", 0.0))
        self.replay.clear()
        self.rehearsal.clear()
        self.map_key = None
        self.clear_pending()

        for k, mem in ckpt.get("memories", {}).items():
            s = mem["states"].cpu().numpy().astype(np.float32)
            if len(s) == 0:
                continue
            buf = ReplayBuffer(REHEARSAL_PER_MAP, self.state_dim, self.prioritized, self.replay.alpha)
            buf.push_batch(
                s,
                mem["actions"].cpu().numpy().astype(np.int64),
                mem["rewards"].cpu().numpy().astype(np.float32),
                mem["next_states"].cpu().numpy().astype(np.float32),
                mem["dones"].cpu().numpy().astype(np.float32),
                np.ones(len(s), dtype=np.bool_),
                mem["discounts"].cpu().numpy().astype(np.float32),
            )
            self.rehearsal[k] = buf

        return ckpt.get("extra", {})
