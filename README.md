# Quasar artifact

This artifact accompanies the USENIX Security shepherding revision of Quasar, a multilinear polynomial commitment scheme using quasi-abelian (QA) codes and a BaseFold tail. It includes the CPU and CUDA implementations, benchmark drivers, archived samples, and scripts that regenerate the evaluation tables. The [November 2026 public preprint](https://eprint.iacr.org/2026/1839) describes an earlier evaluation. Table names below follow the shepherding manuscript.

## Build and verify

The measurements used an AMD EPYC 9754 (128 physical cores, four NUMA nodes), 512 GB RAM, Ubuntu 22.04.5 LTS, Rust nightly 2026-08-10 (rustc 1.99.0-nightly, `969b803cb`), and `-C target-cpu=native`. PCS and matrix experiments use 32 Rayon workers. QA encoding uses one and eight CPU workers for the manuscript table. Recorded benchmark affinities are in [the run profiles](config/experiments.json).

The GPU was an NVIDIA GeForce RTX 5090 (SM 120, 32,607 MiB reported VRAM) with CUDA toolkit 12.8.93. The artifact smoke test used driver 570.133.07. The historical run ledger does not identify its driver build. To reproduce the build, use Linux x86-64, Rustup, Python 3.11 or newer, a C compiler and linker, and Git. CUDA builds also need a CUDA 12.8 compiler, a compatible NVIDIA driver, and the CUDA runtime library. The smoke commands fit within 1 GiB of GPU memory on the validation host.

From a clean checkout, with network access for Rustup, crates.io and three Git dependencies pinned by `plonkish/Cargo.lock`:

```sh
export RUSTFLAGS="-C target-cpu=native"
cargo build --locked --release --manifest-path plonkish/Cargo.toml \
  -p qa-gpu-overlay --bin quasar_d3 --bin qa_cpu_scaling
mkdir -p out/validation
seed=0a44d637de0890a091f65d0936bcdc03f3b588e31e077c39973fa7104cba58d7
plonkish/target/release/quasar_d3 12 8 11 9 4 1 "$seed" out/validation/cpu-smoke.csv
python3 scripts/render_tables.py
diff -ru tables out/tables
```

The D3 smoke fixes a public setup seed and uses reduced test parameters. The CSV contains an accepted warm-up and an accepted measured opening. The archived table parameters and full-run seeds are in [the run profiles](config/experiments.json) and [security ledgers](security/).

For CUDA:

```sh
export CUDA_HOME=/usr/local/cuda
export QUASAR_CUDA_ARCHS=120
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo build --locked --release --manifest-path plonkish/Cargo.toml \
  -p qa-gpu-overlay --features cuda --bins
plonkish/target/release/quasar_d3 --gpu 16 12 8 11 9 4 1 "$seed" out/validation/gpu-smoke.csv
```

Both smoke commands should report 49,984 opening bytes. The CUDA command checks the GPU actually runs the selector, both WHT sumchecks, and the final batch sumcheck and reports 30 CUDA sumcheck round calls for the smoke dimensions.

## Reproduce the manuscript tables

Run `python3 scripts/render_tables.py` to produce LaTeX, CSV and notes under `out/tables/`. The renderer uses the formal samples for each selected profile. Missing measurements are blank. [Table reconciliation](docs/manuscript-audit.md) records two manuscript rounding discrepancies, the actual sample counts, and the security scope of each comparison.

| Manuscript table | Archived input in `data/raw/` | Rerun from this checkout |
| --- | --- | --- |
| `tab:qs-encoding` | `qa_encoding.csv` | All CPU and CUDA QA encoder rows |
| `tab:qs-cpu` | `quasar_d3.csv`, `basefold_followup.csv`, `pcs_m127_raw.csv`, `qafold_matched_parallel.csv`, `era_paper_interleaved_32t.csv`, `pcs_goldilocks_raw.csv` | Quasar D3. BaseFold, QAPCS, Brakedown, BrakingBase, QAFold, ERA, and WHIR rows are regenerated from archived observations. |
| `tab:qs-gpu` | `quasar_d3_gpu.csv`, `tensorzkp_quasar_exclusive.csv` | Quasar D3. TensorZKP-derived rows are from archived measurements. |
| `tab:matrix-app` | `matrix_multiplication_raw.csv` | Quasar DP23. BaseFold, Brakedown, and QAPCS rows are from archived measurements. |
| Opening breakdown diagnostic | `quasar_opening_detailed.csv`, `quasar_opening_managed.csv` | Quasar DP23 CPU, CUDA resident, and CUDA managed profiles. The overlapping timers explain the historical profile in the commented manuscript paragraph. |

The replay script uses the actual recorded settings and prints each command. Successful reruns write CSV and logs under `out/runs/<experiment>/<case>/`. Choose a fresh `--out` for a second run. To adapt affinity to a different host, pass `--cpus` with a physical-core list appropriate to that experiment. Timings will vary with the host and competing processes.

```sh
python3 scripts/reproduce.py qa 12-cpu 14-cpu 18-cpu 20-cpu 22-cpu 24-cpu 25-cpu
python3 scripts/reproduce.py qa 12-gpu 14-gpu 18-gpu 20-gpu 22-gpu 24-gpu 25-gpu
python3 scripts/reproduce.py d3-cpu 22 24 26 28
python3 scripts/reproduce.py d3-gpu 22 24 26 28
python3 scripts/reproduce.py matmul 24 28 30
python3 scripts/reproduce.py opening-cpu 20 22 24 26 28 30
python3 scripts/reproduce.py opening-gpu 20 22 24 26 28 30
```

`d3-gpu 20 30` reproduces two supplemental sizes. At 30 the encoded matrix takes 32 GiB by itself, larger than the RTX 5090's device capacity, so the replay uses host-backed managed memory and a 16-row batch. Resident runs use a 64-row batch. End-to-end GPU times include host-to-device and device-to-host transfer, synchronization, and host work. Host reads of managed columns and page migration are included when incurred. The standalone QA encoder's wall time includes synchronized H2D and D2H copies, while its CUDA kernel column sums encoding and assembly events.

## Parameters, metrics and resources

All runnable paper profiles use Mersenne127 and rate 1/2. Use local disks with a few GiB free for cached build dependencies and output. The following resource observations describe the archived host, rather than preallocation guarantees.

| Experiment | Inputs and timings | Archived resource observations |
| --- | --- | --- |
| QA encoding | One QA word, size $2^k$, $k=12,14,18,20,22,24,25$ in the paper. Setup is separate. One warm-up and three measured samples. | The CUDA run at $2^{25}$ used about 3.49 GiB of VRAM, including 3 GiB in retained encoder buffers. |
| Standalone Quasar D3 CPU | $k=22,24,26,28$. 256 QA rows, BLAKE2s Merkle and Keccak256 transcript. Setup, witness generation and public evaluation are outside prover timing. | Measured peak RSS about 0.24, 0.95, 3.81 and 15.34 GiB. |
| Standalone Quasar D3 CUDA | Same proof protocol and queries as CPU at the four common sizes. Commit encodes and builds the full column Merkle tree. Open accelerates reductions and folding, with host transcript and verifier. | Measured peak VRAM about 0.69, 1.28, 3.61 and 12.96 GiB. The managed $2^{30}$ run uses host memory for the 32 GiB codeword plus witness/setup and scratch. |
| Matrix application DP23 CPU | (A) is $32\times n$, (B) is $n\times n$, (C) is $32\times n$. $k=24,28,30$ gives $n=2^{12},2^{14},2^{15}$. Commit includes the input layout and copies. Prover also includes application preparation, degree-two sumcheck and three PCS openings. | Quasar peak RSS around 1.08, 17.39 and 67.00 GiB. Allow additional RAM for the OS and input preparation. |
| DP23 opening breakdown | $k=20,22,24,26,28,30$, with a 16-row managed GPU batch at 30. Nested BaseFold, sumcheck and Merkle intervals overlap. | Resident codewords occupy $2^{k+1}\times16$ B before scratch, retained trees and host memory. At 30 use the managed profile on a 32 GiB card. |

D3 uses the two WHT sumchecks and the strict integer radii $3h<d$ for QA and every RFC layer. For $k=22,24,26,28$, QA query counts are **443, 454, 464, 474**, and RFC path counts are **514, 538, 564, 592**. The ledgers charge bad setup and record at least 100 bits in the ideal public-coin IOP model. A ROM security exponent would require a concrete compiler and hash-query budget. To recalculate the ledgers:

```sh
python3 scripts/quasar_d3_security.py --main-table
python3 scripts/quasar_d3_security.py --gpu-table
```

The matrix application and opening breakdown use the earlier DP23 single-WHT reduction with a Khatam-calibrated BaseFold tail. The matrix driver uses separate query profiles for A/C and B and charges their composition. Standalone proof sizes exclude the public commitment. Matrix proof sizes include three commitments. Prover is the mean of per-sample totals. The evaluation tables use KiB for CPU PCS, MiB for GPU PCS, and decimal MB for the matrix application.

## Provenance, validation and licensing

- [Manuscript and data audit](docs/manuscript-audit.md)
- [Validation commands and outcomes](docs/validation.md)
- [Source and data notices](NOTICE.md)
- [MIT license](LICENSE) and component licenses in [LICENSES](LICENSES/) and [plonky2_util](plonkish/plonky2_util/)

The original experiment repository and submission material are maintained independently. This checkout contains synthetic benchmark data and the numerical baseline observations. The BaseFold code in the crate is Quasar's tail implementation.
