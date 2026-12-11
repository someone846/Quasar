# Release validation

Validation ran from a fresh Git clone of the curated source on Ubuntu 22.04.5 LTS and an EPYC 9754. The installed `nightly` alias resolved to the pinned 2026-08-10 toolchain, rustc 1.99.0-nightly (969b803cb). The dependency cache was populated in advance. Cargo compiled new targets with `--locked --offline`. CUDA compilation used toolkit 12.8.93 with SM 120. The live RTX 5090 reported driver 570.133.07.

The following commands were run from the clone. `CARGO_HOME` pointed to the existing dependency cache.

```sh
export RUSTUP_TOOLCHAIN=nightly
export RUSTFLAGS="-C target-cpu=native"
mkdir -p out/validation
python3 scripts/render_tables.py
diff -ru tables out/tables
python3 scripts/quasar_d3_security.py --main-table
python3 scripts/quasar_d3_security.py --gpu-table
git diff --exit-code -- security

cargo build --offline --locked --release --manifest-path plonkish/Cargo.toml \
  -p qa-gpu-overlay --bin quasar_d3 --bin qa_cpu_scaling
seed=0a44d637de0890a091f65d0936bcdc03f3b588e31e077c39973fa7104cba58d7
plonkish/target/release/quasar_d3 12 8 11 9 4 1 "$seed" out/validation/cpu-smoke.csv
python3 scripts/reproduce.py qa 12-cpu --cpus 0-7
cargo bench --offline --locked --manifest-path plonkish/Cargo.toml -p benchmark \
  --bench matmul_bench -- --smoke --output out/validation/matrix-smoke.csv

export CUDA_HOME=/usr/local/cuda
export QUASAR_CUDA_ARCHS=120
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
cargo build --offline --locked --release --manifest-path plonkish/Cargo.toml \
  -p qa-gpu-overlay --features cuda --bins
QUASAR_PROFILE_OPEN=1 plonkish/target/release/quasar_gpu --backend cpu --opening dp23 \
  --total-k 12 --log-rows 8 --threads 4 --warmups 1 --samples 1 \
  --explicit-parameters 11,1,9,0 --output out/validation/dp23-opening-smoke.csv
plonkish/target/release/quasar_d3 --gpu 16 12 8 11 9 4 1 "$seed" out/validation/gpu-smoke.csv
plonkish/target/release/qa_gpu_shepherding 12 > out/validation/qa-gpu-smoke.csv
```

| Check | Outcome |
| --- | --- |
| Clean CPU and CUDA builds | Both passed. Cargo reported unused-import and stable-feature warnings. |
| CPU and CUDA D3, $N=2^{12}$ | Both verified the warm-up and measured sample. Each opening serialized to 49,984 bytes. The resident CUDA case recorded 30 sumcheck round calls. |
| QA encoder, $N=2^{12}$ | CPU serial, parallel and profiling codewords matched. The CUDA encoder matched the CPU reference and emitted three measured rows. |
| DP23 matrix | The small Quasar matrix run verified the sumcheck and three openings. |
| DP23 opening breakdown | The small CPU proof verified and emitted nested BaseFold and outer profiling records. |
| Archived results and security ledgers | Table regeneration matched all checked-in generated files. Both D3 security ledgers regenerated without changes. |
| Release-content review | Tracked files were checked for token and key formats, absolute private paths, symlinks, submodules, proof blobs, and binaries. Third-party source notices accompany the retained files. Baseline records contain benchmark measurements. |

The full-size sweeps and baseline implementations were not run as part of the release validation. The generator uses the archived raw data for the manuscript measurements. [Manuscript reconciliation](manuscript-audit.md)
