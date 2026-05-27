from __future__ import annotations

import hydra
from omegaconf import DictConfig

from framework.experiment import build_datamodule, build_fit_kwargs, build_task, build_trainer


@hydra.main(config_path="configs", config_name="sur2occ.yaml", version_base="1.3")
def main(cfg: DictConfig) -> None:
    trainer = build_trainer(cfg)
    datamodule = build_datamodule(cfg)
    task = build_task(cfg)

    trainer.fit(
        model=task,
        datamodule=datamodule,
        **build_fit_kwargs(trainer, cfg),
    )


if __name__ == "__main__":
    main()
