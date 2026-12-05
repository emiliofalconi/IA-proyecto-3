"""
CLI training & convergence benchmark for HEIST RL — Escape del Museo Láser.
Trains Double Dueling DQN on the chosen museum level, logs learning progress,
evaluates greedy (epsilon=0) escape rate, and saves a verified .pt checkpoint.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .dqn import DoubleDuelingDQNAgent
from .env import MuseumHeistEnv

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def train_and_evaluate(level: int = 1, episodes: int = 120, agents: int = 12, save_name: str | None = None) -> Dict[str, Any]:
    env = MuseumHeistEnv(level_id=level, num_agents=agents)
    agent = DoubleDuelingDQNAgent()
    history: List[Dict[str, Any]] = []
    totals = {"diamonds": 0, "escapes": 0, "eliminations": 0, "best_escape_rate": 0.0}

    t0 = time.perf_counter()
    best_eval_escape = -1.0
    best_eval_reward = -1e9
    best_ckpt_path = MODELS_DIR / (save_name or f"nivel{level}_entrenado.pt")

    obs = env.reset()
    step_acc = 0

    for ep in range(1, episodes + 1):
        while True:
            alive_before = np.array([a.alive for a in env.agents], dtype=np.bool_)
            actions, explores = agent.select_actions(obs, alive_before)
            next_obs, rewards, dones, ep_done, info = env.step(actions, explores=explores, record_events=False)

            agent.store_transitions(obs, actions, rewards, next_obs, dones, alive_before)
            step_acc += 1
            if step_acc >= 3:
                step_acc = 0
                agent.train_step(updates=1)

            obs = next_obs
            if ep_done:
                agent.decay_epsilon()
                agent.train_step(updates=6)

                totals["diamonds"] += int(info["diamonds"])
                totals["escapes"] += int(info["escapes"])
                totals["eliminations"] += int(info["eliminations"])
                totals["best_escape_rate"] = max(totals["best_escape_rate"], float(info["escape_rate"]))

                rec = {
                    **info,
                    "epsilon": round(float(agent.epsilon), 4),
                    "loss": round(float(agent.smooth_loss), 4),
                }
                history.append(rec)
                obs = env.reset()
                break

        if ep % 15 == 0 or ep == episodes:
            recent = history[-10:]
            avg_r = float(np.mean([h["mean_reward"] for h in recent]))
            avg_d = float(np.mean([h["diamond_rate"] for h in recent]))
            avg_e = float(np.mean([h["escape_rate"] for h in recent]))
            elapsed = time.perf_counter() - t0
            print(
                f"[Lvl {level} | Ep {ep:3d}/{episodes}] "
                f"AvgR={avg_r:6.1f} | Diamond={avg_d:5.1f}% | Escape={avg_e:5.1f}% | "
                f"Eps={agent.epsilon:.3f} | Loss={agent.smooth_loss:.3f} | {elapsed:.1f}s",
                flush=True,
            )

            # Periodic greedy evaluation (3 waves with epsilon=0) to snapshot best weights
            if ep >= 30:
                eval_res = evaluate_greedy(agent, level=level, waves=3, agents=agents)
                print(
                    f"   -> Eval Greedy: AvgR={eval_res['mean_reward']:.1f} | "
                    f"Diamond={eval_res['diamond_rate']:.1f}% | Escape={eval_res['escape_rate']:.1f}%",
                    flush=True,
                )
                if (
                    eval_res["escape_rate"] > best_eval_escape
                    or (eval_res["escape_rate"] == best_eval_escape and eval_res["mean_reward"] > best_eval_reward)
                ):
                    best_eval_escape = eval_res["escape_rate"]
                    best_eval_reward = eval_res["mean_reward"]
                    agent.save(
                        str(best_ckpt_path),
                        extra={
                            "level_id": level,
                            "episode": ep,
                            "history": history[-200:],
                            "totals": dict(totals),
                        },
                    )

    print(f"\nMejor modelo guardado en: {best_ckpt_path} (Escape greedy={best_eval_escape:.1f}%, Reward={best_eval_reward:.1f})")
    return {"best_escape": best_eval_escape, "best_reward": best_eval_reward, "path": str(best_ckpt_path)}


def evaluate_greedy(agent: DoubleDuelingDQNAgent, level: int = 1, waves: int = 3, agents: int = 12) -> Dict[str, float]:
    prev_eval = agent.eval_mode
    agent.eval_mode = True
    env = MuseumHeistEnv(level_id=level, num_agents=agents)
    rs, ds, es = [], [], []
    for _ in range(waves):
        obs = env.reset()
        while True:
            alive_before = np.array([a.alive for a in env.agents], dtype=np.bool_)
            actions, _ = agent.select_actions(obs, alive_before)
            obs, _, _, ep_done, info = env.step(actions, record_events=False)
            if ep_done:
                rs.append(info["mean_reward"])
                ds.append(info["diamond_rate"])
                es.append(info["escape_rate"])
                break
    agent.eval_mode = prev_eval
    return {
        "mean_reward": float(np.mean(rs)),
        "diamond_rate": float(np.mean(ds)),
        "escape_rate": float(np.mean(es)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark & train HEIST RL Double Dueling DQN")
    parser.add_argument("--level", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--agents", type=int, default=12)
    parser.add_argument("--save", type=str, default=None)
    args = parser.parse_args()
    train_and_evaluate(level=args.level, episodes=args.episodes, agents=args.agents, save_name=args.save)


if __name__ == "__main__":
    main()
