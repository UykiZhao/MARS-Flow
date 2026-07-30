from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mars_flow.data import prepare_flow_csv, save_prepared_data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert station entry/exit flow CSV data to the MARS-Flow array format."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    data = prepare_flow_csv(args.input)
    save_prepared_data(args.output, data)
    print(
        f"saved {data.values.shape[0]} timestamps, "
        f"{data.values.shape[1]} stations to {args.output}"
    )


if __name__ == "__main__":
    main()
