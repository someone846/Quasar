#!/usr/bin/env python3
"""Replay a Quasar benchmark using the archived configuration and a local build."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILD = ROOT / "plonkish/target/release"


def main():
    cases = json.loads((ROOT / "config/experiments.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=cases)
    parser.add_argument("case", nargs="*", help="Case IDs, or all cases when omitted")
    parser.add_argument("--cpus", help="Override the recorded taskset CPU list")
    parser.add_argument("--build", type=Path, default=DEFAULT_BUILD)
    parser.add_argument("--out", type=Path, default=ROOT / "out/runs")
    args = parser.parse_args()
    experiment = cases[args.experiment]
    for key in args.case or sorted(experiment, key=lambda item: int(item.split("-")[0])):
        if key not in experiment:
            parser.error(f"unknown case {key}: {', '.join(experiment)}")
        case = experiment[key]
        out = (args.out / args.experiment / key).resolve()
        out.mkdir(parents=True, exist_ok=False)
        binary = args.build.resolve() / case["binary"]
        affinity = ["taskset", "-c", args.cpus or case["cpus"]]
        if case["binary"] == "matmul_bench":
            command = ["cargo", "bench", "--locked", "--manifest-path",
                       str(ROOT / "plonkish/Cargo.toml"), "-p", "benchmark",
                       "--bench", "matmul_bench", "--"]
        else:
            command = [str(binary)]
        options = case["args"][:]
        if not case.get("csv_stdout"):
            name = "qa" if options[-1:] == ["--output-prefix"] else "result.csv"
            options.append(str(out / name))
        env = {**os.environ, **case["env"]}
        command = affinity + command + options
        metadata = {"command": command, "overrides": case["env"],
                    "archived_binary_sha256": case["recorded_binary_sha256"]}
        if binary.is_file():
            with binary.open("rb") as stream:
                metadata["local_binary_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(shlex.join(command), flush=True)
        stdout = "result.csv" if case.get("csv_stdout") else "run.log"
        with (out / stdout).open("w") as log, (out / "stderr.log").open("w") as stderr:
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=stderr, check=True)


if __name__ == "__main__":
    main()
