"""Exercise the installed extension, without importing the source directory."""

import math
import os
import struct
import tempfile
import threading
import unittest
from pathlib import Path

import operant


class CpuPolicies(unittest.TestCase):
    def test_all_action_layouts_and_atomic_export(self):
        # Valid v6 zero-weight MLP fixtures. Greedy categorical ties select the last index.
        layouts = [(2, 0, 0, 1), (0, 2, 0, [0.0, 0.0]), (5, 0, 0x32, [1, 2])]
        with tempfile.TemporaryDirectory() as root:
            for logits, dims, branches, expected in layouts:
                path = Path(root) / "fixture.policy"
                header = struct.pack(
                    "<8s11I", b"OPRNTPOL", 6, 1, 32, 4, 16, logits, dims, 0, 0, 0, branches
                )
                path.write_bytes(header + bytes(4 * (16 * 32 + 32 * 32 + 32 * 16)))
                actor = operant.Policy.load(path)
                self.assertEqual(actor.obs_dim, 4)
                self.assertEqual(actor.act_batch([[0] * 4] * 2), [expected, expected])
                for invalid in ([], [[0] * 3], [[0] * 5], [[math.nan] * 4]):
                    with self.assertRaises(ValueError):
                        actor.act_batch(invalid)
                with self.assertRaises(ValueError):
                    actor.act_batch([[0] * 4], resets=[])
                actor.save(path)
                self.assertEqual(operant.Policy.load(path).act_batch([[0] * 4]), [expected])
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                operant.Policy.load(path)
            with self.assertRaises(FileNotFoundError):
                operant.Policy.load(Path(root) / "missing.policy")


@unittest.skipUnless(os.getenv("OPERANT_REQUIRE_GPU") == "1", "requires CUDA wheel and device")
class GpuTraining(unittest.TestCase):
    def test_validation(self):
        for options in ({"env": "unknown"}, {"agents": 1}, {"lr": math.nan}, {"gamma": 2.0}):
            with self.assertRaises(ValueError):
                operant.PPO(**options)

    def test_recurrent_training_keeps_state_and_releases_gil(self):
        with tempfile.TemporaryDirectory() as root, operant.PPO(
            agents=256, horizon=16, total_timesteps=8192
        ) as trainer:
            with self.assertRaises(ValueError):
                trainer.train(0)
            first = trainer.train(steps=1)
            self.assertEqual(first["total_steps"], 4096)
            progress = threading.Event()
            timer = threading.Timer(0.01, progress.set)
            timer.start()
            try:
                last = trainer.train(steps=4096 * 128)
                self.assertTrue(progress.is_set())
            finally:
                timer.join()
            self.assertEqual(last["total_steps"], 4096 * 129)
            self.assertEqual(last["perf/lr"], 0.0)
            self.assertTrue(math.isfinite(last["ppo/value_loss"]))
            path = Path(root) / "actor.policy"
            trainer.save(path)
            rows = [[0.01] * 4, [-0.02] * 4]
            actor = trainer.policy()
            self.assertEqual(actor.act_batch(rows), operant.Policy.load(path).act_batch(rows))
            with self.assertRaises(ValueError):
                actor.act_batch(rows[:1])
            self.assertIn(actor.act_batch(rows[:1], resets=[True])[0], (0, 1))
        with self.assertRaises(RuntimeError):
            trainer.train(steps=1)

    def test_continuous_async(self):
        with operant.PPO("Pendulum", agents=256, execution="async") as trainer:
            stats = trainer.train(steps=32768, target_kl=10.0)
            self.assertEqual(stats["steps"], 32768)
            [[action]] = trainer.policy().act_batch([[1.0, 0.0, 0.0]])
            self.assertLessEqual(abs(action), 1.0)


if __name__ == "__main__":
    unittest.main()
