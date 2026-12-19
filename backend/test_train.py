"""Assertion-based tests for backend.train_benchmark."""

from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path

import numpy as np

from .dqn import DoubleDuelingDQNAgent
from .train_benchmark import evaluate, evaluate_greedy, train_and_evaluate


def test_tiny_train_checkpoint_and_json() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "tiny.pt"
        json_path = Path(tmpdir) / "report.json"

        report = train_and_evaluate(
            level=1,
            episodes=31,
            agents=4,
            save_name=str(ckpt_path),
            seed=7,
            capacity=10_000,
            eval_every=15,
            json_path=str(json_path),
            val_waves=1,
            test_waves=1,
        )

        assert ckpt_path.exists(), "checkpoint file was not created"
        assert json_path.exists(), "JSON report file was not created"

        # Verify checkpoint loads cleanly and preserves server.py extra keys + val_score
        reloaded = DoubleDuelingDQNAgent()
        extra = reloaded.load(str(ckpt_path))
        for key in ("level_id", "episode", "history", "totals", "val_score"):
            assert key in extra, f"missing extra key in checkpoint: {key}"
        assert extra["level_id"] == 1
        assert extra["episode"] in (30, 31)
        assert isinstance(extra["history"], list) and len(extra["history"]) <= 200
        assert isinstance(extra["totals"], dict)

        # Verify JSON structure on disk matches returned report
        disk_report = json.loads(json_path.read_text(encoding="utf-8"))
        for key in ("config", "history", "validation", "best_episode", "test", "seconds"):
            assert key in report, f"missing report key: {key}"
            assert key in disk_report, f"missing disk JSON key: {key}"

        assert len(report["history"]) == 31, f"expected 31 history entries, got {len(report['history'])}"
        hist_keys = {"episode", "mean_reward", "escape_rate", "diamond_rate", "epsilon", "loss"}
        assert set(report["history"][0].keys()) == hist_keys

        val_eps = [v["episode"] for v in report["validation"]]
        assert val_eps == [30, 31], f"expected validations at [30, 31], got {val_eps}"
        for v in report["validation"]:
            assert {"episode", "score", "per_spec"} <= set(v.keys())
            assert "level:1" in v["per_spec"]

        assert report["best_episode"] in (30, 31)
        for subset in ("level1", "level2", "level3", "unseen"):
            assert subset in report["test"], f"missing test subset: {subset}"
            assert {"escape", "diamond"} <= set(report["test"][subset].keys())

        # Verify evaluate_greedy wrapper
        greedy_res = evaluate_greedy(reloaded, level=1, waves=1, agents=4)
        assert {"mean_reward", "diamond_rate", "escape_rate"} == set(greedy_res.keys())


def test_evaluate_preserves_rng_and_eval_mode() -> None:
    agent = DoubleDuelingDQNAgent(buffer_capacity=1_000)
    agent.eval_mode = False

    random.seed(12345)
    np.random.seed(12345)
    py_before = random.getstate()
    np_before = np.random.get_state()

    res1 = evaluate(agent, [("level", 1), ("seed", 800_001)], waves=1, agents=4, eval_seed=999)
    py_after = random.getstate()
    np_after = np.random.get_state()

    assert agent.eval_mode is False, "evaluate did not restore agent.eval_mode"
    assert py_before == py_after, "evaluate mutated Python random state"
    assert np_before[0] == np_after[0] and np.array_equal(np_before[1], np_after[1]) and np_before[2:] == np_after[2:], (
        "evaluate mutated NumPy random state"
    )
    assert {"level:1", "seed:800001"} == set(res1.keys())

    # Same eval_seed should produce identical metrics
    res2 = evaluate(agent, [("level", 1), ("seed", 800_001)], waves=1, agents=4, eval_seed=999)
    assert res1 == res2, f"evaluate not deterministic for fixed eval_seed: {res1} vs {res2}"


def test_random_baseline() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = Path(tmpdir) / "random.json"
        report = train_and_evaluate(
            level=1,
            episodes=10,
            agents=4,
            seed=11,
            json_path=str(json_path),
            random_baseline=True,
            test_waves=1,
        )
        assert report["history"] == []
        assert report["validation"] == []
        assert report["best_episode"] is None
        assert json_path.exists()
        for subset in ("level1", "level2", "level3", "unseen"):
            assert subset in report["test"]
            assert {"escape", "diamond"} <= set(report["test"][subset].keys())


def main() -> None:
    test_tiny_train_checkpoint_and_json()
    test_evaluate_preserves_rng_and_eval_mode()
    test_random_baseline()
    print("OK")


if __name__ == "__main__":
    main()
