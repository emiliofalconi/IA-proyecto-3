"""
PyTorch Double Dueling Deep Q-Network (Double Dueling DQN) with
Ape-X style per-agent epsilon diversity, fast NumPy replay buffer,
Polyak soft target updates, live neural telemetry, and checkpoint I/O.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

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


class ReplayBuffer:
    """Zero-allocation NumPy ring-buffer experience replay memory."""

    def __init__(self, capacity: int = 75_000, state_dim: int = STATE_DIM):
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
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
    ) -> int:
        """Push only transitions for agents that were alive before the step."""
        indices = np.nonzero(mask)[0]
        count = len(indices)
        if count == 0:
            return 0
        for idx in indices:
            p = self.ptr
            self.states[p] = states[idx]
            self.actions[p] = actions[idx]
            self.rewards[p] = rewards[idx]
            self.next_states[p] = next_states[idx]
            self.dones[p] = 1.0 if dones[idx] else 0.0
            self.ptr = (p + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1
        return count

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idxs = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[idxs],
            self.actions[idxs],
            self.rewards[idxs],
            self.next_states[idxs],
            self.dones[idxs],
        )

    def clear(self) -> None:
        self.ptr = 0
        self.size = 0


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
        eps_decay_episodes: int = 110,
        buffer_capacity: int = 75_000,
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
        self.eps_decay_episodes = eps_decay_episodes
        self.epsilon = eps_start
        self.eval_mode = False

        self.online_net = DuelingQNetwork(state_dim, action_dim).to(self.device)
        self.target_net = DuelingQNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=lr)
        self.replay = ReplayBuffer(capacity=buffer_capacity, state_dim=state_dim)

        self.train_steps: int = 0
        self._lr_steps: int = 0
        self.episodes_trained: int = 0
        self.last_loss: float = 0.0
        self.smooth_loss: float = 0.0
        self.total_transitions: int = 0

    def reset_brain(self) -> None:
        """Re-initialize network weights, optimizer, replay buffer, and exploration."""
        self.online_net = DuelingQNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_net = DuelingQNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=self.lr)
        self.replay.clear()
        self.epsilon = self.eps_start
        self.train_steps = 0
        self._lr_steps = 0
        self.episodes_trained = 0
        self.last_loss = 0.0
        self.smooth_loss = 0.0
        self.total_transitions = 0

    def on_map_changed(self) -> None:
        """Clear stale experiences from the previous map and refresh exploration while keeping learned weights."""
        self.replay.clear()
        if not self.eval_mode and self.train_steps > 0:
            self.epsilon = max(self.epsilon, 0.35)
            self._lr_steps = min(self._lr_steps, 3000)
            for pg in self.optimizer.param_groups:
                pg["lr"] = max(pg["lr"], self.lr * 0.65)

    def decay_epsilon(self) -> None:
        """Smooth exponential epsilon decay per completed wave/episode."""
        self.episodes_trained += 1
        self.epsilon = max(self.eps_min, self.epsilon * 0.972)

    def select_actions(
        self, obs: np.ndarray, alive_mask: np.ndarray
    ) -> Tuple[List[int], List[bool]]:
        """
        Select actions for all parallel agents using Ape-X style per-agent epsilon diversity:
        - Agent 0 (and Agent 1 when N >= 6) act as low-epsilon elite scouts to showcase current best policy
          and seed high-reward trajectories into the shared Replay Buffer.
        - Remaining agents explore at staggered multiples around self.epsilon.
        """
        n = obs.shape[0]
        actions = [0] * n
        explores = [False] * n

        with torch.no_grad():
            t_obs = torch.from_numpy(obs).to(self.device)
            q_vals = self.online_net(t_obs).cpu().numpy()
        greedy_actions = np.argmax(q_vals, axis=1)

        for i in range(n):
            if not alive_mask[i]:
                actions[i] = 0
                explores[i] = False
                continue

            if self.eval_mode:
                # Tiny 1.5% DeepMind Atari-style tie-breaker prevents deterministic corner lock
                agent_eps = 0.0 if i == 0 else 0.015
            elif i == 0:
                # Elite scout: mostly exploits so user sees the current best learned policy immediately
                agent_eps = min(self.epsilon * 0.25, 0.08) if self.train_steps > 120 else self.epsilon * 0.65
            elif i == 1 and n >= 6:
                agent_eps = self.epsilon * 0.45
            else:
                # Staggered exploration across the squad
                spread = 0.6 + 0.75 * (i / max(1, n - 1))
                agent_eps = min(0.98, self.epsilon * spread)

            if np.random.random() < agent_eps:
                actions[i] = int(np.random.randint(0, self.action_dim))
                explores[i] = True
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
    ) -> None:
        added = self.replay.push_batch(
            states,
            np.asarray(actions, dtype=np.int64),
            rewards,
            next_states,
            dones,
            alive_before,
        )
        self.total_transitions += added

    def train_step(self, updates: int = 1) -> Optional[float]:
        """Run `updates` Double Dueling DQN gradient steps with soft target updates."""
        if self.eval_mode or self.replay.size < max(self.batch_size, 512):
            return None

        loss_val = 0.0
        for _ in range(updates):
            s, a, r, ns, d = self.replay.sample(self.batch_size)
            s_t = torch.from_numpy(s).to(self.device)
            a_t = torch.from_numpy(a).unsqueeze(1).to(self.device)
            r_t = torch.from_numpy(r).unsqueeze(1).to(self.device)
            ns_t = torch.from_numpy(ns).to(self.device)
            d_t = torch.from_numpy(d).unsqueeze(1).to(self.device)

            # Current Q(s, a)
            q_pred = self.online_net(s_t).gather(1, a_t)

            # Double DQN target: argmax from online_net, evaluation from target_net
            with torch.no_grad():
                next_actions = self.online_net(ns_t).argmax(dim=1, keepdim=True)
                next_q = self.target_net(ns_t).gather(1, next_actions)
                q_target = r_t + self.gamma * (1.0 - d_t) * next_q

            loss = F.smooth_l1_loss(q_pred, q_target)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), 5.0)
            self.optimizer.step()

            # Soft target network update (Polyak averaging)
            with torch.no_grad():
                for tp, op in zip(self.target_net.parameters(), self.online_net.parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(op.data, alpha=self.tau)

            loss_val = float(loss.item())
            self.train_steps += 1
            self._lr_steps += 1
            # Smoothly anneal learning rate from lr down to 0.25*lr for rock-solid late stability
            if self._lr_steps % 250 == 0:
                decay = max(0.25, 1.0 - (self._lr_steps / 9000.0) * 0.75)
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

    def save(self, path: str, extra: Optional[Dict[str, Any]] = None) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "train_steps": self.train_steps,
            "episodes_trained": self.episodes_trained,
            "smooth_loss": self.smooth_loss,
            "extra": extra or {},
        }
        torch.save(payload, path)

    def load(self, path: str) -> Dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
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
        return ckpt.get("extra", {})
