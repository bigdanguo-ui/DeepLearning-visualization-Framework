# Use a single base training config

Training experiment configs use one Hydra base file, `configs/base_train.yaml`, for shared experiment metadata, run defaults, and Lightning Trainer defaults. Individual experiment configs include it with `defaults: [base_train, _self_]` and override only the experiment name, device list, data module, and task-specific settings.

Amended by ADR 0009 and the component-config migration: component-style experiments still compose `configs/base_train.yaml` directly. They keep `task` explicit in the experiment config so the loss, optimizer, freeze policy, component initialization, and component wiring are visible next to the `components` block.
