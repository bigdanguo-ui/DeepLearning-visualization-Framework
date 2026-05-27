# Centralize path roots

Training configs centralize machine-specific path roots in `paths.result_root` and `paths.dataset_root`. Experiment configs still show the concrete dataset and checkpoint subpaths so they remain readable, while moving between machines only requires overriding the roots.
