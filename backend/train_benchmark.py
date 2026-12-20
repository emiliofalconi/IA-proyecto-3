"""
Reproducible CLI for training, ablation, validation, and testing of HEIST RL.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .dqn import DoubleDuelingDQNAgent
from .env import NUM_ACTIONS, MuseumHeistEnv

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
VAL_SEEDS = tuple(range(800_001, 800_009))
TEST_UNSEEN_SEEDS = tuple(range(900_001, 900_021))
VAL_EVAL_SEED = 1_000_003
TEST_EVAL_SEED = 2_000_003

Spec = Tuple[str, int]


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _resolve_save_path(save_name: Optional[str], level: int, varied_maps: bool) -> Path:
    if save_name is None:
        default_name = "variado_entrenado.pt" if varied_maps else f"nivel{level}_entrenado.pt"
        return MODELS_DIR / default_name
    p = Path(save_name)
    return p if (p.is_absolute() or len(p.parts) > 1) else MODELS_DIR / p


def run_wave(env: MuseumHeistEnv, agent: Optional[DoubleDuelingDQNAgent]) -> Dict[str, Any]:
    """Run a single evaluation wave with a greedy agent or uniformly random actions."""
    prev_eval = agent.eval_mode if agent is not None else False
    if agent is not None:
        agent.eval_mode = True
    try:
        obs = env.reset()
        while True:
            alive_before = np.array([a.alive for a in env.agents], dtype=np.bool_)
            if agent is None:
                actions = [
                    int(np.random.randint(0, NUM_ACTIONS)) if alive_before[i] else 0
                    for i in range(env.num_agents)
                ]
            else:
                actions, _ = agent.select_actions(obs, alive_before)
            obs, _, _, ep_done, info = env.step(actions, record_events=False)
            if ep_done:
                return info
    finally:
        if agent is not None:
            agent.eval_mode = prev_eval


def evaluate(
    agent: Optional[DoubleDuelingDQNAgent],
    specs: Sequence[Spec],
    waves: int = 5,
    agents: int = 12,
    env_kwargs: Optional[Dict[str, Any]] = None,
    eval_seed: int = VAL_EVAL_SEED,
) -> Dict[str, Dict[str, float]]:
    """Evaluate agent (or random policy if None) on map specs without mutating training RNG."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    prev_eval = agent.eval_mode if agent is not None else False
    if agent is not None:
        agent.eval_mode = True

    results: Dict[str, Dict[str, float]] = {}
    try:
        random.seed(eval_seed)
        np.random.seed(eval_seed)
        env = MuseumHeistEnv(level_id=1, num_agents=agents, **(env_kwargs or {}))

        for kind, val in specs:
            if kind == "level":
                env.load_level(val)
            elif kind == "seed":
                env.load_procedural(val)
            else:
                raise ValueError(f"Unknown spec kind: {kind}")

            es: List[float] = []
            ds: List[float] = []
            rs: List[float] = []
            for _ in range(waves):
                info = run_wave(env, agent)
                es.append(float(info["escape_rate"]))
                ds.append(float(info["diamond_rate"]))
                rs.append(float(info["mean_reward"]))

            results[f"{kind}:{val}"] = {
                "escape": round(float(np.mean(es)), 2),
                "diamond": round(float(np.mean(ds)), 2),
                "reward": round(float(np.mean(rs)), 2),
            }
    finally:
        if agent is not None:
            agent.eval_mode = prev_eval
        random.setstate(py_state)
        np.random.set_state(np_state)

    return results


def evaluate_greedy(
    agent: DoubleDuelingDQNAgent,
    level: int = 1,
    waves: int = 3,
    agents: int = 12,
    env_kwargs: Optional[Dict[str, Any]] = None,
    eval_seed: int = VAL_EVAL_SEED,
) -> Dict[str, float]:
    """Thin wrapper evaluating greedy performance on a single built-in level."""
    res = evaluate(
        agent,
        [("level", level)],
        waves=waves,
        agents=agents,
        env_kwargs=env_kwargs,
        eval_seed=eval_seed,
    )[f"level:{level}"]
    return {
        "mean_reward": res["reward"],
        "diamond_rate": res["diamond"],
        "escape_rate": res["escape"],
    }


def _run_validation(
    agent: DoubleDuelingDQNAgent,
    level: int,
    varied_maps: bool,
    agents: int,
    env_kwargs: Dict[str, Any],
    val_waves: Optional[int],
) -> Tuple[float, float, Dict[str, Dict[str, float]]]:
    if varied_maps:
        lvl_w = 2 if val_waves is None else val_waves
        proc_w = 1 if val_waves is None else min(1, val_waves)
        per_spec = evaluate(
            agent,
            [("level", 1), ("level", 2), ("level", 3)],
            waves=lvl_w,
            agents=agents,
            env_kwargs=env_kwargs,
            eval_seed=VAL_EVAL_SEED,
        )
        per_spec.update(
            evaluate(
                agent,
                [("seed", s) for s in VAL_SEEDS],
                waves=proc_w,
                agents=agents,
                env_kwargs=env_kwargs,
                eval_seed=VAL_EVAL_SEED + 1,
            )
        )
    else:
        w = 5 if val_waves is None else val_waves
        per_spec = evaluate(
            agent,
            [("level", level)],
            waves=w,
            agents=agents,
            env_kwargs=env_kwargs,
            eval_seed=VAL_EVAL_SEED,
        )

    score = float(np.mean([v["escape"] for v in per_spec.values()]))
    mean_reward = float(np.mean([v["reward"] for v in per_spec.values()]))
    return score, mean_reward, per_spec


def _run_test_suite(
    agent: Optional[DoubleDuelingDQNAgent],
    agents: int,
    env_kwargs: Dict[str, Any],
    test_waves: Optional[int],
) -> Dict[str, Dict[str, float]]:
    lvl_w = 15 if test_waves is None else test_waves
    unseen_w = 2 if test_waves is None else min(2, test_waves)

    lvl_res = evaluate(
        agent,
        [("level", 1), ("level", 2), ("level", 3)],
        waves=lvl_w,
        agents=agents,
        env_kwargs=env_kwargs,
        eval_seed=TEST_EVAL_SEED,
    )
    unseen_res = evaluate(
        agent,
        [("seed", s) for s in TEST_UNSEEN_SEEDS],
        waves=unseen_w,
        agents=agents,
        env_kwargs=env_kwargs,
        eval_seed=TEST_EVAL_SEED + 1,
    )
    return {
        "level1": {"escape": lvl_res["level:1"]["escape"], "diamond": lvl_res["level:1"]["diamond"]},
        "level2": {"escape": lvl_res["level:2"]["escape"], "diamond": lvl_res["level:2"]["diamond"]},
        "level3": {"escape": lvl_res["level:3"]["escape"], "diamond": lvl_res["level:3"]["diamond"]},
        "unseen": {
            "escape": round(float(np.mean([v["escape"] for v in unseen_res.values()])), 2),
            "diamond": round(float(np.mean([v["diamond"] for v in unseen_res.values()])), 2),
        },
    }


def _print_test_table(test_res: Dict[str, Dict[str, float]], elapsed: float, best_ep: Optional[int]) -> None:
    header = "Resultados de prueba (base aleatoria)" if best_ep is None else f"Resultados de prueba (mejor ep={best_ep})"
    print(f"\n{header} [{elapsed:.1f}s]")
    print(f"{'Conjunto':<12} {'Escape%':>8} {'Diamante%':>10}")
    print("-" * 32)
    labels = [("level1", "Nivel 1"), ("level2", "Nivel 2"), ("level3", "Nivel 3"), ("unseen", "No vistos")]
    for key, label in labels:
        row = test_res[key]
        print(f"{label:<12} {row['escape']:>8.1f} {row['diamond']:>10.1f}")


def train_and_evaluate(
    level: int = 1,
    episodes: int = 120,
    agents: int = 12,
    save_name: Optional[str] = None,
    seed: int = 42,
    capacity: int = 300_000,
    n_step: int = 3,
    per: bool = True,
    progress_weight: float = 0.085,
    elim_penalty: float = 40.0,
    eps_decay: float = 0.972,
    lr_anneal: int = 9_000,
    varied_maps: bool = False,
    eval_every: int = 15,
    threads: Optional[int] = None,
    json_path: Optional[str] = None,
    init_path: Optional[str] = None,
    random_baseline: bool = False,
    val_waves: Optional[int] = None,
    test_waves: Optional[int] = None,
    guided: bool = True,
    hold_explore: bool = True,
) -> Dict[str, Any]:
    """Train, validate, checkpoint best weights, and run the final test suite."""
    t0 = time.perf_counter()
    _set_global_seed(seed)

    env_kwargs: Dict[str, Any] = {
        "progress_weight": progress_weight,
        "elim_penalty": elim_penalty,
    }
    best_ckpt_path = _resolve_save_path(save_name, level, varied_maps)
    config: Dict[str, Any] = {
        "level": level,
        "episodes": episodes,
        "agents": agents,
        "save": str(best_ckpt_path),
        "seed": seed,
        "capacity": capacity,
        "n_step": n_step,
        "per": per,
        "progress_weight": progress_weight,
        "elim_penalty": elim_penalty,
        "eps_decay": eps_decay,
        "lr_anneal": lr_anneal,
        "varied_maps": varied_maps,
        "eval_every": eval_every,
        "threads": threads,
        "init": init_path,
        "random_baseline": random_baseline,
        "guided": guided,
        "hold_explore": hold_explore,
    }

    history: List[Dict[str, Any]] = []
    validation: List[Dict[str, Any]] = []
    best_episode: Optional[int] = None

    if random_baseline:
        if threads is not None:
            torch.set_num_threads(threads)
        test_res = _run_test_suite(None, agents=agents, env_kwargs=env_kwargs, test_waves=test_waves)
        elapsed = round(time.perf_counter() - t0, 2)
        _print_test_table(test_res, elapsed, best_episode)
        report: Dict[str, Any] = {
            "config": config,
            "history": history,
            "validation": validation,
            "best_episode": best_episode,
            "test": test_res,
            "seconds": elapsed,
        }
        if json_path:
            out = Path(json_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    env = MuseumHeistEnv(level_id=level, num_agents=agents, **env_kwargs)
    agent = DoubleDuelingDQNAgent(
        buffer_capacity=capacity,
        n_step=n_step,
        prioritized=per,
        eps_decay=eps_decay,
        lr_anneal_steps=lr_anneal,
        guided=guided,
        hold_explore=hold_explore,
    )
    if threads is not None:
        torch.set_num_threads(threads)
    if init_path:
        agent.load(init_path)
    agent.on_map_changed("varied" if varied_maps else (env.level_id, env.seed), refresh_exploration=False)

    totals = {"diamonds": 0, "escapes": 0, "eliminations": 0, "best_escape_rate": 0.0}
    best_score = -1.0
    best_val_reward = -1e9
    map_rng = random.Random(seed)

    obs = env.reset()
    step_acc = 0
    mode_tag = "Variado" if varied_maps else f"Niv {level}"

    for ep in range(1, episodes + 1):
        if varied_maps and ep > 1:
            env.load_random_map(map_rng, seed_range=(1, 100_000))
            agent.clear_pending()
            obs = env.get_observations()

        while True:
            alive_before = np.array([a.alive for a in env.agents], dtype=np.bool_)
            actions, explores = agent.select_actions(obs, alive_before)
            next_obs, rewards, dones, ep_done, info = env.step(
                actions, explores=explores, record_events=False
            )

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
                totals["best_escape_rate"] = max(
                    totals["best_escape_rate"], float(info["escape_rate"])
                )

                history.append(
                    {
                        "episode": ep,
                        "mean_reward": float(info["mean_reward"]),
                        "escape_rate": float(info["escape_rate"]),
                        "diamond_rate": float(info["diamond_rate"]),
                        "epsilon": round(float(agent.epsilon), 4),
                        "loss": round(float(agent.smooth_loss), 4),
                    }
                )
                if not varied_maps and ep < episodes:
                    obs = env.reset()
                break

        if ep % eval_every == 0 or ep == episodes:
            recent = history[-10:]
            avg_r = float(np.mean([h["mean_reward"] for h in recent]))
            avg_d = float(np.mean([h["diamond_rate"] for h in recent]))
            avg_e = float(np.mean([h["escape_rate"] for h in recent]))
            elapsed_now = time.perf_counter() - t0
            print(
                f"[{mode_tag} | Ep {ep:3d}/{episodes}] "
                f"Recomp={avg_r:6.1f} | Diam={avg_d:5.1f}% | Esc={avg_e:5.1f}% | "
                f"Eps={agent.epsilon:.3f} | Loss={agent.smooth_loss:.3f} | {elapsed_now:.1f}s",
                flush=True,
            )

            if ep >= 30 or ep == episodes:
                val_score, val_reward, per_spec = _run_validation(
                    agent,
                    level=level,
                    varied_maps=varied_maps,
                    agents=agents,
                    env_kwargs=env_kwargs,
                    val_waves=val_waves,
                )
                validation.append(
                    {"episode": ep, "score": round(val_score, 2), "per_spec": per_spec}
                )
                improved = (val_score > best_score) or (
                    val_score == best_score and val_reward > best_val_reward
                )
                marker = " *mejor*" if improved else ""
                print(
                    f"   -> Val: Esc={val_score:.1f}% | Recomp={val_reward:.1f}{marker}",
                    flush=True,
                )
                if improved:
                    best_score = val_score
                    best_val_reward = val_reward
                    best_episode = ep
                    agent.save(
                        str(best_ckpt_path),
                        extra={
                            "level_id": level,
                            "episode": ep,
                            "history": history[-200:],
                            "totals": dict(totals),
                            "val_score": round(val_score, 2),
                        },
                    )

    if best_ckpt_path.exists():
        agent.load(str(best_ckpt_path))
        print(f"\nMejor modelo cargado: {best_ckpt_path} (ep={best_episode}, val={best_score:.1f}%)")

    test_res = _run_test_suite(agent, agents=agents, env_kwargs=env_kwargs, test_waves=test_waves)
    elapsed = round(time.perf_counter() - t0, 2)
    _print_test_table(test_res, elapsed, best_episode)

    report = {
        "config": config,
        "history": history,
        "validation": validation,
        "best_episode": best_episode,
        "test": test_res,
        "seconds": elapsed,
    }
    if json_path:
        out = Path(json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrenamiento, ablación y prueba de HEIST RL")
    parser.add_argument("--level", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--agents", type=int, default=12)
    parser.add_argument("--save", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--capacity", type=int, default=300_000)
    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--per", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--progress-weight", type=float, default=0.085)
    parser.add_argument("--elim-penalty", type=float, default=40.0)
    parser.add_argument("--eps-decay", type=float, default=0.972)
    parser.add_argument("--lr-anneal", type=int, default=9_000)
    parser.add_argument("--varied-maps", action="store_true")
    parser.add_argument("--eval-every", type=int, default=15)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--json", dest="json_path", type=str, default=None)
    parser.add_argument("--init", dest="init_path", type=str, default=None)
    parser.add_argument("--random-baseline", action="store_true")
    parser.add_argument("--guided", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hold-explore", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    train_and_evaluate(
        level=args.level,
        episodes=args.episodes,
        agents=args.agents,
        save_name=args.save,
        seed=args.seed,
        capacity=args.capacity,
        n_step=args.n_step,
        per=args.per,
        progress_weight=args.progress_weight,
        elim_penalty=args.elim_penalty,
        eps_decay=args.eps_decay,
        lr_anneal=args.lr_anneal,
        varied_maps=args.varied_maps,
        eval_every=args.eval_every,
        threads=args.threads,
        json_path=args.json_path,
        init_path=args.init_path,
        random_baseline=args.random_baseline,
        guided=args.guided,
        hold_explore=args.hold_explore,
    )


if __name__ == "__main__":
    main()
