# Split train outputs and freeze policy

Training outputs and parameter freezing are separate task concerns. Experiment configs use `task.train_outputs` to choose which branches participate in forward and loss computation, and `task.freeze` to choose which named model parts are trainable; this replaces overloaded mode strings such as `train_mode: topology_head_only`.
