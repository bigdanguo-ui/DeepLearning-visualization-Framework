from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from framework.gui_config_compile import compile_gui_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="编译 GUI 前端会话并写出最终 config.yaml。")
    parser.add_argument("--session", default="-", help="GUI 会话 JSON 路径；使用 '-' 从 stdin 读取。")
    parser.add_argument("--out", required=True, help="最终 config.yaml 输出路径。")
    args = parser.parse_args(argv)

    session = _read_session(args.session)
    result = compile_gui_config(
        session=session,
        out_path=args.out,
        project_root=REPO_ROOT,
    )
    payload = {
        "ok": result.exit_code == 0,
        "exitCode": result.exit_code,
        "configPath": str(result.config_path),
        "diagnostics": result.diagnostics,
        "files": {
            "configYaml": result.config_path.read_text(encoding="utf-8") if result.config_path.exists() else None,
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return result.exit_code


def _read_session(session_arg: str) -> dict[str, object]:
    if session_arg == "-":
        value = json.loads(sys.stdin.read())
    else:
        value = json.loads(Path(session_arg).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("GUI session JSON must be an object.")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
