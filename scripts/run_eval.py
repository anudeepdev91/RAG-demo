"""
CLI to run offline evaluation on the golden QA set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval import run_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evaluation against golden QA.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.")
    parser.add_argument(
        "--dataset", default="data/eval/golden_qa.jsonl", help="Path to golden QA jsonl."
    )
    parser.add_argument(
        "--out", default="data/eval/report.json", help="Where to write the report."
    )
    args = parser.parse_args()

    report = run_eval(config_path=args.config, dataset_path=args.dataset)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {out_path}")
    print(f"Total evaluated: {report.get('total')}")


if __name__ == "__main__":
    main()
