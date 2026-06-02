from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from framework.gui_run_job import list_gui_job_outputs, prepare_gui_job_config, run_gui_job  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a GUI train or predict job and emit JSONL events.")
    parser.add_argument("--job-type", help="train or predict")
    parser.add_argument("--job-id")
    parser.add_argument("--page-id")
    parser.add_argument("--config", help="Prepared job config.yaml path.")
    parser.add_argument("--output-dir", help="Prepared job output directory.")
    parser.add_argument("--source-config", help="Runnable source config.yaml to snapshot before running.")
    parser.add_argument("--output-root", default="outputs/gui-jobs", help="Root directory for prepared GUI jobs.")
    parser.add_argument("--prepare-only", action="store_true", help="Only create the job config snapshot and metadata.")
    parser.add_argument("--list-outputs", action="store_true", help="Print the output manifest for --output-dir as JSON.")
    args = parser.parse_args(argv)

    if args.list_outputs:
        if not args.output_dir:
            parser.error("--list-outputs requires --output-dir")
        print(json.dumps(list_gui_job_outputs(args.output_dir), ensure_ascii=False))
        return 0

    if not args.job_type or not args.job_id or not args.page_id:
        parser.error("--job-type, --job-id and --page-id are required unless --list-outputs is used")

    config_path = args.config
    output_dir = args.output_dir
    if args.source_config:
        prepared = prepare_gui_job_config(
            source_config_path=args.source_config,
            job_type=args.job_type,
            job_id=args.job_id,
            page_id=args.page_id,
            output_root=args.output_root,
        )
        config_path = str(prepared.config_path)
        output_dir = str(prepared.output_dir)
        if args.prepare_only:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "job_id": prepared.job_id,
                        "page_id": prepared.page_id,
                        "job_type": prepared.job_type,
                        "config_path": str(prepared.config_path.resolve()),
                        "output_dir": str(prepared.output_dir.resolve()),
                        "metadata_path": str(prepared.metadata_path.resolve()),
                    },
                    ensure_ascii=False,
                )
            )
            return 0

    if not config_path or not output_dir:
        parser.error("either --config and --output-dir, or --source-config, are required")

    return run_gui_job(
        job_type=args.job_type,
        job_id=args.job_id,
        page_id=args.page_id,
        config_path=config_path,
        output_dir=output_dir,
        emit=_emit_jsonl,
    )


def _emit_jsonl(event: dict[str, Any]) -> None:
    print(json.dumps(event, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
