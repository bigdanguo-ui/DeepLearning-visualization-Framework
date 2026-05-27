from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from framework.gui_export import export_graph_json, has_error_diagnostics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出组件执行图 graph.json。")
    parser.add_argument("--config", required=True, help="实验配置 YAML 路径。")
    parser.add_argument("--template-dir", default=None, help="组件组合模板目录。")
    parser.add_argument("--out", required=True, help="graph.json 输出目录。")
    args = parser.parse_args(argv)

    graph_path, graph = export_graph_json(
        config_path=args.config,
        template_dir=args.template_dir,
        out_dir=args.out,
        project_root=REPO_ROOT,
    )
    print(f"wrote {graph_path}")
    return 1 if has_error_diagnostics(graph) else 0


if __name__ == "__main__":
    raise SystemExit(main())
