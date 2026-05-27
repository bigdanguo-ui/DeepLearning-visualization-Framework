# Separate resume and initialization checkpoints

Training resume checkpoints and initialization checkpoints are different concepts and use different config names. `run.resume_from_checkpoint` restores an interrupted training run including optimizer and step state, while `task.init_components.<component>.checkpoint` initializes specific component weights before a new run such as fine-tuning or head-only training.
