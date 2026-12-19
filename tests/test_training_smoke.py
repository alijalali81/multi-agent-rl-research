import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_continuous import main as train_continuous_main  # noqa: E402
from scripts.train_qmix import main as train_qmix_main  # noqa: E402


class TestTrainingScriptsSmoke(unittest.TestCase):
    def test_continuous_algos_smoke(self):
        for algo in ("maddpg", "matd3", "mappo", "ippo", "happo"):
            with self.subTest(algo=algo):
                buf = io.StringIO()
                argv = [
                    "train_continuous.py",
                    "--algo", algo,
                    "--episodes", "2",
                    "--seed", "0",
                    "--device", "cpu",
                    "--log-every", "100",
                    "--no-plot",
                    "--rollout-steps", "16",
                    "--batch-size", "8",
                    "--warmup-steps", "8",
                    "--minibatch-size", "8",
                    "--ppo-epochs", "1",
                    "--hidden", "16", "16",
                ]
                with contextlib.redirect_stdout(buf):
                    old_argv = sys.argv
                    sys.argv = argv
                    try:
                        train_continuous_main()
                    finally:
                        sys.argv = old_argv

    def test_qmix_script_smoke(self):
        buf = io.StringIO()
        argv = [
            "train_qmix.py",
            "--episodes", "2",
            "--seed", "0",
            "--device", "cpu",
            "--log-every", "100",
            "--no-plot",
            "--batch-size", "8",
            "--warmup-steps", "8",
            "--hidden", "16", "16",
            "--mixing-embed-dim", "8",
        ]
        with contextlib.redirect_stdout(buf):
            old_argv = sys.argv
            sys.argv = argv
            try:
                train_qmix_main()
            finally:
                sys.argv = old_argv


if __name__ == "__main__":
    unittest.main()
