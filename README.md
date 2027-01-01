# Bipedal Walker Reinforcement Learning

Two continuous-control agents implemented in PyTorch: Soft Actor-Critic (SAC) for standard terrain, and Twin Delayed Deep Deterministic Policy Gradient (TD3) for harder terrain. The original coursework used Durham's Walker environment; this refinement adds a standard Gymnasium/Box2D runner so the agent implementations can be exercised without course-specific infrastructure.

## Agent designs

| SAC | TD3 |
| --- | --- |
| Stochastic tanh-squashed Gaussian actor | Deterministic tanh actor |
| Twin critics and entropy-temperature learning | Twin critics and delayed policy updates |
| Replay buffer and soft target updates | Replay buffer, target-policy smoothing and soft target updates |

Both retain the original discount, target-update coefficient, neural-network sizes, reward scaling and training hyperparameters in their default configs. The runner records raw Gymnasium episode returns and trains with the original reward floor and scale. Truncations end an episode without being treated as absorbing terminal states.

## Original experimental evidence

The [original coursework report](docs/report.pdf) describes a 1,000-episode easy-environment SAC run with a late plateau near 231–233 and a 2,000-episode hardcore run with a final-100 mean of 145.9 and median of 186.3.

![Original SAC learning curve](results/sac_original.png)

![Original hardcore learning curve](results/hardcore_original.png)

**Attribution caveat:** the original report calls the hardcore run “TQC-style” in places, whereas the supplied hardcore code implements TD3. The raw logs and trained checkpoints are unavailable. The reported hardcore curve is therefore presented as historical report evidence, not a verified TD3 result. These are selected coursework runs, not a multi-seed benchmark.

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

Smoke runs deliberately use smaller networks, a small replay buffer and short episodes to trigger optimiser updates quickly. They demonstrate execution, not learned walking ability. The standard environment and changed termination handling mean new scores are not directly comparable to the original Durham-wrapper runs.

## Structure

- `src/agents/`: SAC and TD3 implementations.
- `src/train.py`, `src/evaluate.py`: reproducible Gymnasium command-line runners.
- `tests/`: real-environment optimiser and checkpoint tests.
- `results/`: figures extracted from the original report.
- `docs/`: report, validation and original code reference.

[Local verification notes](docs/verification.md).
