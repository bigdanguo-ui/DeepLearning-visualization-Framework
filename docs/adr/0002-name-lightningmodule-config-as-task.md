# Name LightningModule config as task

The top-level experiment config will use `task` for the LightningModule instead of `model`, because in this project **model** is easily confused with the pure network structure. The training task owns training steps, validation steps, optimizer setup, losses, metrics, and artifact writing, while its nested `network` config describes the replaceable PyTorch network structure. The old `model` key is not supported, so stale configs fail clearly instead of preserving the ambiguity.
