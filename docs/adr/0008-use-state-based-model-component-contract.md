# Use state-based model component contract

Replaceable model parts will implement a state-based component contract: each component reads named inputs from a shared state dictionary and writes named outputs back to that state. Component configs are written in visual top-to-bottom order and declare `inputs` and `outputs` using dot paths such as `batch.pts_surface`, `vae.latent`, `cond.latent`, and `pred.latent`, which supports both simple chains and components with multiple inputs without hiding dependencies in positional arguments.
