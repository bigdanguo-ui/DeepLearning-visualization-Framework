# Use Hydra targets for component instantiation

The framework will keep Hydra `_target_` as the mechanism for replacing data modules and training tasks, instead of introducing a separate project registry. Thin builder functions may wrap `hydra.utils.instantiate` for clearer framework boundaries, path handling, type checks, and error messages, but component selection remains in the experiment configuration.
