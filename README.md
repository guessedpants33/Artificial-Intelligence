# Bipedal Walker Reinforcement Learning

I built two PyTorch agents to tackle Bipedal Walker. I used Soft Actor-Critic (SAC) on standard terrain and implemented Twin Delayed Deep Deterministic Policy Gradient (TD3) for the harder terrain. I originally worked with Durham’s Walker environment. You can run both agents here with Gymnasium and Box2D.

## Agent designs

| SAC | TD3 |
| --- | --- |
| Stochastic tanh-squashed Gaussian actor | Deterministic tanh actor |
| Twin critics and entropy-temperature learning | Twin critics and delayed policy updates |
| Replay buffer and soft target updates | Replay buffer, target-policy smoothing and soft target updates |

I kept my original network sizes, discount factor, target updates and reward scaling. I log raw episode returns so you can see how the walker performs before I apply the reward floor and scaling for training. I treat time limits separately from terminal states.

## What I found

In [my coursework report](docs/report.pdf), I recorded a plateau around 231–233 points towards the end of 1,000 SAC episodes. Across the final 100 episodes of my 2,000-episode hardcore run, I recorded a mean of 145.9 and a median of 186.3.

![Original SAC learning curve](results/sac_original.png)

![Original hardcore learning curve](results/hardcore_original.png)

I described the hardcore run as “TQC-style” in parts of my report, but my archived code implements TD3. Without the logs or checkpoints, I can’t confirm which version produced the curve. I’d need to repeat the experiment across several seeds to compare the two agents reliably.

## Run

Python 3.10–3.12, CPU PyTorch, Gymnasium and Box2D. Install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m src.train --algorithm sac --out runs/sac
python -m src.train --algorithm td3 --hardcore --out runs/td3
python -m src.evaluate runs/sac/actor.pt --episodes 5
```

Training is CPU-based, and full runs can be long. Output directories contain raw episode returns, a configuration and an actor checkpoint. Evaluation uses a separate seed and deterministic actions.

For a quick offline functionality check on the actual physics environment:

```bash
python -m unittest discover -s tests -v
python -m src.train --algorithm sac --smoke --out runs/sac-smoke
python -m src.train --algorithm td3 --hardcore --smoke --out runs/td3-smoke
python -m src.evaluate runs/sac-smoke/actor.pt --episodes 1 --max-steps 12
```

I use smaller networks, a smaller replay buffer and shorter episodes for these checks so both agents reach an optimiser update quickly. To assess walking ability, you’ll need a full training run. The environment and termination rules differ from my Durham experiments.

## Structure

- `src/agents/`: SAC and TD3 implementations.
- `src/train.py`, `src/evaluate.py`: reproducible Gymnasium command-line runners.
- `tests/`: real-environment optimiser and checkpoint tests.
- `results/`: figures extracted from my coursework report.
- `docs/`: report, validation and original code reference.

[Local verification notes](docs/verification.md).
