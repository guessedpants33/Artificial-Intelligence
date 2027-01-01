import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
import numpy as np
import torch
from src.train import run

class AgentTests(unittest.TestCase):
    def test_both_agents_update(self):
        with tempfile.TemporaryDirectory() as f:
            for algorithm in ("sac","td3"):
                with self.subTest(algorithm=algorithm):
                    args=Namespace(algorithm=algorithm,hardcore=algorithm=="td3",episodes=2,
                                   max_steps=12,seed=42,threads=1,smoke=True,out=str(Path(f)/algorithm))
                    rows=run(args)
                    self.assertGreater(rows[-1]["updates"],0)
                    self.assertTrue(np.isfinite([r["episode_return"] for r in rows]).all())
                    checkpoint=torch.load(Path(args.out)/"actor.pt",weights_only=True)
                    self.assertTrue(all(torch.isfinite(x).all().item() for x in checkpoint["actor"].values()))

if __name__=="__main__":
    unittest.main()
