# Local verification

Executed with Python 3.12.16, PyTorch 2.7.1+cpu, Gymnasium 1.4.0 and Box2D 2.3.10 on Linux. The integration test passed for both agents in the real standard and hardcore Walker environments. Each smoke training run completed 24 environment steps and 21 optimiser/update iterations, saved a finite actor state and loaded that state for a separate deterministic evaluation episode.

These checks do not establish convergence, reproduce the Durham custom environment or verify historical scores. Full training and original logs are unavailable. The report uses inconsistent terminology for the hardcore result, noted in the README.
