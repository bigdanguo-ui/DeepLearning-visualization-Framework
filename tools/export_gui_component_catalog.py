from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from framework.gui_component_catalog import build_component_catalog, catalog_to_json  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export GUI component catalog JSON.")
    parser.add_argument(
        "--module",
        action="append",
        dest="modules",
        help="Python module to scan for ModelComponent classes. Can be passed multiple times.",
    )
    args = parser.parse_args(argv)

    catalog = (
        build_component_catalog(module_names=tuple(args.modules))
        if args.modules
        else build_component_catalog()
    )
    sys.stdout.write(catalog_to_json(catalog))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
