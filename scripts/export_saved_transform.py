"""Export only numerical transforms from an existing record; never estimate poses."""

import argparse
import json
from pathlib import Path

import numpy as np

from nova.preprocess import clean_transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--class-name")
    parser.add_argument("--sample", help="Exact original filename for a JSONL record")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("use a new output path")
    if args.input.suffix == ".npz":
        with np.load(args.input, allow_pickle=False) as archive:
            record = {
                key: archive[key] for key in ("center0", "align_T", "norm_center", "norm_scale")
            }
    elif args.input.suffix == ".jsonl":
        if not args.class_name or not args.sample:
            parser.error("JSONL requires --class-name and --sample")
        rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
        rows = [
            row
            for row in rows
            if row.get("class_name") == args.class_name and row.get("file") == args.sample
        ]
        if len(rows) != 1:
            raise ValueError("expected exactly one matching saved transform")
        record = rows[0]
        if record.get("status") != "OK":
            raise ValueError("saved registration was not successful")
    else:
        record = json.loads(args.input.read_text())
    result = clean_transform(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
