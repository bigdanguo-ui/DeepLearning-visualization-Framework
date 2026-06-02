from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from omegaconf import OmegaConf

from framework.gui_run_job import (
    list_gui_job_outputs,
    make_gui_job_event,
    make_metric_event,
    prepare_gui_job_config,
    run_gui_job,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPO_ROOT / "tools" / "run_gui_job.py"


class GuiRunJobTests(unittest.TestCase):
    def test_event_protocol_contains_stable_lifecycle_and_metric_fields(self) -> None:
        now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)

        started = make_gui_job_event(
            event_type="job_started",
            job_id="job-1",
            page_id="page-a",
            job_type="train",
            config_path="D:/job/config.yaml",
            output_dir="D:/job",
            now=now,
        )
        metric = make_metric_event(
            job_id="job-1",
            page_id="page-a",
            metric="loss",
            value=1.25,
            stage="train",
            step=10,
            epoch=2,
            now=now,
        )

        self.assertEqual(
            {
                "type": "job_started",
                "job_id": "job-1",
                "page_id": "page-a",
                "job_type": "train",
                "timestamp": "2026-01-02T03:04:05Z",
                "config_path": "D:/job/config.yaml",
                "output_dir": "D:/job",
            },
            started,
        )
        self.assertEqual("metric_updated", metric["type"])
        self.assertEqual("loss", metric["metric"])
        self.assertEqual(1.25, metric["value"])
        self.assertEqual("train", metric["stage"])
        self.assertEqual(10, metric["step"])
        self.assertEqual(2, metric["epoch"])
        self.assertNotIn("tensor", metric)

    def test_prepare_train_job_config_writes_isolated_snapshot_without_touching_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_config = root / "source.yaml"
            output_root = root / "jobs"
            source_text = OmegaConf.to_yaml(
                OmegaConf.create(
                    {
                        "experiment": {
                            "project": "gui_project",
                            "name": "source_run",
                            "result_dir": str(root / "original_results"),
                        },
                        "run": {
                            "devices": [0],
                            "batch_size": 2,
                            "resume_from_checkpoint": None,
                            "steps": {
                                "total": 1,
                                "warmup": 0,
                                "log": 1,
                                "checkpoint": 1,
                                "evaluation": 1,
                            },
                        },
                        "trainer": {"devices": "${run.devices}"},
                        "predict": {"output_dir": "original_predict"},
                    }
                )
            )
            source_config.write_text(source_text, encoding="utf-8")

            prepared = prepare_gui_job_config(
                source_config_path=source_config,
                job_type="train",
                job_id="job_0123456789abcdef",
                page_id="page-a",
                output_root=output_root,
                now=datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            )

            self.assertEqual(source_text, source_config.read_text(encoding="utf-8"))
            self.assertEqual(output_root / "gui_project" / "source_run_20260102T030405Z_01234567", prepared.output_dir)
            self.assertEqual(prepared.output_dir / "config.yaml", prepared.config_path)
            self.assertEqual(prepared.output_dir / "gui-job.json", prepared.metadata_path)

            job_config = OmegaConf.load(prepared.config_path)
            self.assertEqual(str(output_root), job_config.experiment.result_dir)
            self.assertEqual("gui_project", job_config.experiment.project)
            self.assertEqual("source_run_20260102T030405Z_01234567", job_config.experiment.name)

            metadata = json.loads(prepared.metadata_path.read_text(encoding="utf-8"))
            self.assertEqual("job_0123456789abcdef", metadata["job_id"])
            self.assertEqual("page-a", metadata["page_id"])
            self.assertEqual("train", metadata["job_type"])
            self.assertEqual(str(source_config.resolve()), metadata["source_config_path"])
            self.assertEqual(str(prepared.config_path.resolve()), metadata["config_path"])
            self.assertEqual(str(prepared.output_dir.resolve()), metadata["output_dir"])
            self.assertNotIn("session", metadata)
            self.assertNotIn("components", metadata)

    def test_run_train_job_emits_lifecycle_events_and_calls_train_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.yaml"
            output_dir = root / "job"
            config_path.write_text("experiment:\n  name: gui_job\n", encoding="utf-8")
            output_dir.mkdir()
            calls: list[Path] = []
            events: list[dict] = []

            exit_code = run_gui_job(
                job_type="train",
                job_id="job-train",
                page_id="page-a",
                config_path=config_path,
                output_dir=output_dir,
                emit=events.append,
                train_runner=lambda path, emit: calls.append(path),
                now=lambda: datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            )

            self.assertEqual(0, exit_code)
            self.assertEqual([config_path], calls)
            self.assertEqual(["job_started", "job_completed"], [event["type"] for event in events])
            self.assertTrue(all(event["job_id"] == "job-train" for event in events))
            self.assertEqual(str(config_path.resolve()), events[0]["config_path"])
            self.assertEqual(str(output_dir.resolve()), events[0]["output_dir"])

    def test_run_job_updates_lightweight_metadata_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.yaml"
            output_dir = root / "job"
            metadata_path = output_dir / "gui-job.json"
            config_path.write_text("experiment:\n  name: gui_job\n", encoding="utf-8")
            output_dir.mkdir()
            metadata_path.write_text(
                json.dumps(
                    {
                        "schema_version": "gui.job.v1",
                        "job_id": "job-meta",
                        "page_id": "page-a",
                        "job_type": "train",
                        "status": "prepared",
                        "ended_at": None,
                    }
                ),
                encoding="utf-8",
            )

            run_gui_job(
                job_type="train",
                job_id="job-meta",
                page_id="page-a",
                config_path=config_path,
                output_dir=output_dir,
                emit=lambda event: None,
                train_runner=lambda path, emit: None,
                now=lambda: datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            )

            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual("completed", metadata["status"])
            self.assertEqual("2026-01-02T03:04:05Z", metadata["ended_at"])
            self.assertNotIn("session", metadata)

    def test_run_predict_job_emits_exported_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.yaml"
            output_dir = root / "job"
            artifact = output_dir / "predict" / "sample" / "pred.result.ply"
            config_path.write_text("predict:\n  output_dir: predict\n", encoding="utf-8")
            artifact.parent.mkdir(parents=True)
            artifact.write_text("ply\n", encoding="utf-8")
            events: list[dict] = []

            exit_code = run_gui_job(
                job_type="predict",
                job_id="job-predict",
                page_id="page-b",
                config_path=config_path,
                output_dir=output_dir,
                emit=events.append,
                predict_runner=lambda path, emit: [artifact],
                now=lambda: datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            )

            self.assertEqual(0, exit_code)
            self.assertEqual(
                ["job_started", "artifact_exported", "job_completed"],
                [event["type"] for event in events],
            )
            self.assertEqual("predict", events[1]["artifact_type"])
            self.assertEqual(str(artifact.resolve()), events[1]["path"])

    def test_run_job_reports_invalid_type_as_failure_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.yaml"
            config_path.write_text("experiment:\n  name: bad\n", encoding="utf-8")
            events: list[dict] = []

            exit_code = run_gui_job(
                job_type="mesh",
                job_id="job-bad",
                page_id="page-c",
                config_path=config_path,
                output_dir=Path(tmp) / "job",
                emit=events.append,
                now=lambda: datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            )

            self.assertEqual(1, exit_code)
            self.assertEqual(["job_failed"], [event["type"] for event in events])
            self.assertIn("unsupported GUI job type", events[0]["message"])

    def test_run_job_distinguishes_keyboard_interrupt_as_cancelled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.yaml"
            config_path.write_text("experiment:\n  name: cancelled\n", encoding="utf-8")
            events: list[dict] = []

            def cancel_runner(path: Path, emit) -> None:
                del path, emit
                raise KeyboardInterrupt

            exit_code = run_gui_job(
                job_type="train",
                job_id="job-cancel",
                page_id="page-c",
                config_path=config_path,
                output_dir=Path(tmp) / "job",
                emit=events.append,
                train_runner=cancel_runner,
                now=lambda: datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            )

            self.assertEqual(130, exit_code)
            self.assertEqual(["job_started", "job_cancelled"], [event["type"] for event in events])

    def test_list_gui_job_outputs_scans_known_artifact_locations_without_parsing_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "job"
            (output_dir / "checkpoint").mkdir(parents=True)
            (output_dir / "predict" / "sample").mkdir(parents=True)
            (output_dir / "log").mkdir(parents=True)
            (output_dir / "config.yaml").write_text("experiment:\n  name: listed\n", encoding="utf-8")
            (output_dir / "gui-job.json").write_text('{"job_id": "job-list"}\n', encoding="utf-8")
            (output_dir / "checkpoint" / "last.ckpt").write_bytes(b"not parsed")
            (output_dir / "predict" / "sample" / "mesh.obj").write_text("not parsed", encoding="utf-8")
            (output_dir / "log" / "train.log").write_text("not parsed", encoding="utf-8")

            manifest = list_gui_job_outputs(output_dir)

            self.assertEqual(str(output_dir.resolve()), manifest["output_dir"])
            self.assertEqual(
                {
                    "config": [str((output_dir / "config.yaml").resolve())],
                    "metadata": [str((output_dir / "gui-job.json").resolve())],
                    "checkpoints": [str((output_dir / "checkpoint" / "last.ckpt").resolve())],
                    "predict": [str((output_dir / "predict" / "sample" / "mesh.obj").resolve())],
                    "logs": [str((output_dir / "log" / "train.log").resolve())],
                },
                manifest["files"],
            )

    def test_cli_emits_jsonl_failure_event_for_invalid_job_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.yaml"
            output_dir = root / "job"
            config_path.write_text("experiment:\n  name: cli_bad\n", encoding="utf-8")

            result = subprocess.run(
                [
                    sys.executable,
                    str(CLI_PATH),
                    "--job-type",
                    "mesh",
                    "--job-id",
                    "job-cli",
                    "--page-id",
                    "page-cli",
                    "--config",
                    str(config_path),
                    "--output-dir",
                    str(output_dir),
                ],
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(1, result.returncode)
            events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
            self.assertEqual(["job_failed"], [event["type"] for event in events])
            self.assertEqual("job-cli", events[0]["job_id"])
            self.assertIn("unsupported GUI job type", events[0]["message"])

    def test_prepare_predict_job_config_points_predict_output_to_job_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_config = root / "predict_source.yaml"
            output_root = root / "jobs"
            source_text = OmegaConf.to_yaml(
                OmegaConf.create(
                    {
                        "experiment": {"project": "gui_project", "name": "predict_base"},
                        "predict": {
                            "input": None,
                            "split": "val",
                            "output_dir": str(root / "shared_predict"),
                            "device": "cpu",
                            "limit": 1,
                            "exports": {"pred.result": "ply"},
                        },
                    }
                )
            )
            source_config.write_text(source_text, encoding="utf-8")

            prepared = prepare_gui_job_config(
                source_config_path=source_config,
                job_type="predict",
                job_id="job_abcdef987654",
                page_id="page-b",
                output_root=output_root,
                now=datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            )

            self.assertEqual(source_text, source_config.read_text(encoding="utf-8"))
            job_config = OmegaConf.load(prepared.config_path)
            self.assertEqual(str(prepared.output_dir / "predict"), job_config.predict.output_dir)
            self.assertEqual("predict_base", job_config.experiment.name)


if __name__ == "__main__":
    unittest.main()
