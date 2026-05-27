# Split experiment, run, and trainer config

Experiment configs will separate project metadata, run strategy, and Lightning Trainer parameters into `experiment`, `run`, and `trainer`. This keeps `trainer` close to Lightning's own API while framework-owned concepts such as project name, output directory, logging mode, batch size, and checkpoint cadence stay in explicit framework config groups.
