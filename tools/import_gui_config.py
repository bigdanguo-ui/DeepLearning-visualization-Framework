from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from framework.gui_config_import import import_gui_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把已有训练 config.yaml 导入为 GUI 前端会话。")
    parser.add_argument("--config", required=True, help="已有训练 config.yaml 路径。")
    args = parser.parse_args(argv)

    result = import_gui_config(
        config_path=args.config,
        project_root=REPO_ROOT,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "exitCode": 0,
                "session": result.session,
                "diagnostics": result.diagnostics,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
