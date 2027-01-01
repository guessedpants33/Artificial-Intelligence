# How I checked my work

I use short runs to check that both agents can interact with the environment, update their weights and reload an actor for deterministic evaluation.

Both tests passed on Linux with Python 3.12.16, PyTorch 2.7.1+cpu, Gymnasium 1.4.0 and Box2D 2.3.10. Each agent completed 24 environment steps and 21 updates, saved finite actor weights and ran a separate evaluation episode.

I can’t compare these short runs directly with my coursework scores. I used Durham’s custom environment for that work, and I don’t have the original logs to resolve the hardcore algorithm label.
