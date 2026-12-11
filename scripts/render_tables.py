#!/usr/bin/env python3
"""Regenerate the four shepherding manuscript tables and the DP23 diagnostic."""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = (22, 24, 26, 28)
CPU_ORDER = ("Quasar", "BaseFold", "QAPCS", "Brakedown", "BrakingBase", "QAFold", "ERA", "WHIR")
MATRIX_ORDER = ("BaseFold", "Brakedown", "QAPCS", "Quasar")
TRUE = {"true", "1"}


def read(name):
    with (ROOT / "data/raw" / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def accepted(row):
    return (row.get("status", "completed") == "completed"
            and row.get("verified", "true").lower() in TRUE
            and row.get("warmup", "false").lower() not in TRUE)


def grouped(rows, size="log_n"):
    groups = defaultdict(list)
    for row in rows:
        if accepted(row):
            groups[int(row[size])].append(row)
    for log_n, samples in groups.items():
        indices = {row["sample"] for row in samples}
        if len(samples) != 3 or len(indices) != 3:
            raise ValueError(f"k={log_n}: expected three distinct verified formal samples")
    return groups


def average(rows, column):
    if not rows or any(not row.get(column) for row in rows):
        return None
    return statistics.fmean(float(row[column]) for row in rows)


def fmt(value, places, divisor=1, thousands=False):
    if value is None:
        return ""
    pattern = ",." if thousands else "."
    return format(value / divisor, f"{pattern}{places}f")


def pcs(rows, proof, seconds=False):
    divisor, places = (1000, 3) if seconds else (1, 2)
    times = [fmt(average(rows, c), places, divisor) for c in ("commit_ms", "open_ms", "prover_ms")]
    verify = fmt(average(rows, "verify_ms"), 2)
    proof = fmt(average(rows, proof), 1 if seconds else 2, 1024 if seconds else 2**20)
    return (*times, verify, proof)


def write(out, stem, columns, rows, notes):
    with (out / f"{stem}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    heading = " & ".join(columns) + r" \\"
    latex_rows = [" & ".join(str(cell).replace("%", r"\%") for cell in row) + r" \\" for row in rows]
    alignment = "r" + ("l" if columns[1] in ("PCS", "Device") else "r") + "r" * (len(columns) - 2)
    content = [rf"\begin{{tabular}}{{{alignment}}}", r"\toprule", heading, r"\midrule",
               *latex_rows, r"\bottomrule", r"\end{tabular}"]
    (out / f"{stem}.tex").write_text("\n".join(content) + "\n")
    if any(cell == "" for row in rows for cell in row):
        notes.append("Empty values indicate unavailable archived measurements for the specified profile.")
    (out / f"{stem}.md").write_text("\n".join(notes) + "\n")


def encoding(out):
    raw = read("qa_encoding")
    serial = grouped(r for r in raw if r["device"] == "CPU" and r["mode"] == "serial")
    cpu8 = grouped(r for r in raw if r["device"] == "CPU" and r["threads"] == "8")
    gpu = grouped(r for r in raw if r["device"] == "GPU")
    rows = []
    for k in (12, 14, 18, 20, 22, 24, 25):
        a, b, c = [average(g[k], "total_ms") for g in (serial, cpu8, gpu)]
        device = average(gpu[k], "kernel_ms")
        rows.append((k, *[fmt(v, 2, thousands=True) for v in (a, b, c, device)],
                     fmt(b / c if b is not None and c else None, 2)))
    write(out, "qs-encoding", ("k", "CPU serial (ms)", "CPU (8T) (ms)", "GPU total (ms)",
                               "CUDA kernels (ms)", "Speedup"), rows,
          ["Manuscript tab:qs-encoding. Three measured samples per row."])


def cpu(out):
    native = read("pcs_m127_raw")
    groups = {s: grouped(r for r in native if r["scheme"] == s)
              for s in ("QAPCS", "Brakedown", "BrakingBase")}
    groups.update({
        "Quasar": grouped(read("quasar_d3")),
        "BaseFold": grouped(r for r in read("basefold_followup") if r["policy"] == "original"),
        "QAFold": grouped(read("qafold_matched_parallel"), size="k"),
        "ERA": grouped(r for r in read("era_paper_interleaved_32t") if r["variant"] == "artifact"),
        "WHIR": grouped(r for r in read("pcs_goldilocks_raw") if r["scheme"] == "WHIR"),
    })
    rows = [(k, scheme, *pcs(groups[scheme][k], "opening_bytes" if scheme == "Quasar" else
                             "proof_bytes", seconds=True))
            for k in MAIN for scheme in CPU_ORDER]
    write(out, "qs-cpu", ("k", "PCS", "Commit (s)", "Eval (s)", "Prover (s)", "Verify (ms)", "Proof (KiB)"),
          rows, ["Manuscript tab:qs-cpu. The ERA row uses the verified 32-thread revised-artifact replay."])


def gpu(out):
    quasar = grouped(r for r in read("quasar_d3_gpu") if r["storage"] == "resident"
                     and r["exclusive_verified"].lower() in TRUE)
    baseline = grouped(r for r in read("tensorzkp_quasar_exclusive") if r["scheme"] == "TensorZKP"
                       and r["storage"] == "resident" and r["exclusive_verified"].lower() in TRUE)
    rows = [(k, s, *pcs(g[k], "opening_bytes")) for k in MAIN
            for s, g in (("Quasar", quasar), ("TensorZKP", baseline))]
    write(out, "qs-gpu", ("k", "PCS", "Commit (ms)", "Eval (ms)", "Prover (ms)", "Verify (ms)", "Proof (MiB)"),
          rows, ["Manuscript tab:qs-gpu. Both implementations use device-resident codewords."])


def matrix(out):
    raw = read("matrix_multiplication_raw")
    groups = {s: grouped(r for r in raw if r["scheme"] == s) for s in MATRIX_ORDER}
    rows = []
    for k in (24, 28, 30):
        for s in MATRIX_ORDER:
            sample = groups[s][k]
            rows.append((k, s, fmt(average(sample, "prover_ms"), 2, 1000),
                         fmt(average(sample, "verify_ms"), 3, 1000),
                         fmt(average(sample, "total_proof_bytes"), 2, 10**6)))
    write(out, "matrix-app", ("k", "PCS", "Prover (s)", "Verify (s)", "Proof (MB)"), rows,
          ["Manuscript tab:matrix-app. Decimal MB includes the three commitments."])


def breakdown(out):
    raw = read("quasar_opening_detailed")
    groups = {device: grouped(r for r in raw if r["device"] == device) for device in ("CPU", "GPU")}
    groups["GPU managed"] = grouped(read("quasar_opening_managed"))
    rows = []
    for device, samples in groups.items():
        sizes = range(20, 31, 2) if device == "CPU" else (30,) if device == "GPU managed" else range(20, 29, 2)
        for k in sizes:
            group = samples[k]
            fractions = [
                ("qa_endpoint_encode_ms", "degree3_sumcheck_ms"),
                ("degree3_sumcheck_ms", "degree2_sumcheck_ms"),
                ("degree3_sumcheck_ms", "degree2_sumcheck_ms", "batch_sumcheck_ms", "fold_sumcheck_ms"),
                ("basefold_open_ms",),
                ("column_multiproof_nested_ms", "fold_merkle_build_ms", "merkle_open_ms"),
                ("other_ms",),
            ]
            values = [statistics.fmean(sum(float(r[c]) for c in phases) / float(r["open_ms"])
                                       for r in group) for phases in fractions] if group else [None] * len(fractions)
            rows.append((k, device, *(f"{v:.2%}" if v is not None else "" for v in values)))
    write(out, "opening-breakdown", ("k", "Device", "QA switch", "Outer sumchecks", "All sumchecks",
                                     "BaseFold open", "Merkle", "Other outer work"), rows,
          ["DP23 diagnostic underlying the commented opening-breakdown paragraph. Inclusive intervals overlap."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "out/tables")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for render in (encoding, cpu, gpu, matrix, breakdown):
        render(args.out)


if __name__ == "__main__":
    main()
