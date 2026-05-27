uv run python -m prepare_data.BuildingPCC.step1_reformat           
uv run python -m prepare_data.BuildingPCC.check_step1_reformat
uv run python -m prepare_data.BuildingPCC.step2_process  
uv run python -m prepare_data.BuildingPCC.check_step2_process
uv run python -m prepare_data.BuildingPCC.step3_compact
uv run python train.py --config-name vae_3d