# Manuscript and measurement audit

The artifact uses the supplied shepherding construction, security appendix, and December evaluation section. The hashes of the construction and security appendix are in [manuscript-hashes.json](../config/manuscript-hashes.json). The [November public preprint](https://opencryptology.org/2026/1839/versions/20261112T202008Z.pdf) has a different evaluation, including a rectangular matrix sweep at $k=25,27,29$ and the earlier hybrid commitment description. The archived manuscript tables here use the December section's square-matrix sweep at $k=24,28,30$ and CUDA D3 standalone openings.

## Executed variants

| Experiment | Provenance | Protocol and security profile |
| --- | --- | --- |
| D3 CPU | Source snapshot `e1b2f35b9d2b3db5e6a9d58b1da95f710ba96229`, measured binary SHA-256 `f9c08c700ec81d36f98c79b0470413f4d60e7ec744e2f6a3403c1377e4519209` | Two WHT reductions, strict QA and RFC integer radii, 100-bit ideal IOP target including setup |
| D3 CUDA | Source snapshot `a2b8614306bdb686bb55be62e565596014f8bf5e`, measured binary SHA-256 `33d3493c2ea1755d3909e6fe95fd60f965ec02585d8116bd1e39d7dc3bd89758` | Same verifier and transcript as D3 CPU. CUDA runs selector, two WHT layers and batch sumchecks. |
| QA encoding | Mersenne127 encoder drivers from the historical experiment workspace, recorded hashes in [the command ledger](../config/experiments.json) | Two transforms and coefficient scaling. This is an encoder timing with no opening or PCS security target. |
| Matrix application | Calibrated DP23 CPU benchmark, measured binary SHA-256 `0a96e29cdc9f40ac960e91cfe0063a603637e762d78bb66deb7b4581eab67c9f` for Quasar | DP23 with a Khatam BaseFold tail. Quasar combined oracle bounds are 100.443, 100.503 and 100.471 bits. Source row profiles are in each archived record. |
| Opening breakdown | Historical DP23 binaries, recorded hashes in [the command ledger](../config/experiments.json) | One cubic WHT reduction and one quadratic sampled-column reduction, followed by batch and fold sumchecks. Inclusive intervals overlap. |

The release starts from the D3 CUDA snapshot, whose recorded source manifest was checked before extracting files. The D3 CPU and CUDA entry points share the native BaseFold RFC. The release removes the optional HyperFold dispatch and stand-alone implementations and strips the baseline switches from the matrix benchmark. This packaging changes crate composition and binary hashes. The raw observations retain the hashes and configurations of the original runs. The [replay command ledger](../config/experiments.json) retains the benchmark flags and public setup seeds while replacing machine-local executable and output paths.

In D3, an online packed RFC commitment is fixed before selector challenges. QA columns are sampled with bounded-domain rejection sampling and Floyd sampling, then sorted before opening. The selector precedes the outer and inner WHT sumchecks, and its endpoint values are appended to the fixed claim list. Boolean-equality weights are drawn for that list before the batch sumcheck. The virtual RFC combines source words using the resulting weights times the equality evaluations at the batch point. The RFC folds the native bit-reversed Boolean coefficient basis, writes each round message before its fold challenge, and stops after $n_2$ folds. The final two-symbol codeword and terminal message are sent before independent uniform path draws. Merkle multiproofs coalesce repeated openings. See [D3 protocol](../plonkish/plonkish_backend/src/pcs/multilinear/quasar/d3.rs) and [D3 RFC](../plonkish/plonkish_backend/src/pcs/multilinear/basefold/d3.rs).

The [D3 ledgers](../security/) retain integer distances and radii, each RFC layer, the separate bad-setup charges, and the batch, folding, QA column, and path error terms. The public sample seeds permit replay of the experiment. The distance guarantee covers the ideal setup distribution. The measurements have no calibrated concrete ROM bit count.

## Evaluation reconciliation

Each rendered group contains **three formal samples**. The quoted manuscript text says five measured runs, which is inconsistent with these logs. All Quasar D3 groups have one additional verified warm-up. The archived CPU ERA replay and matrix benchmark also use one verified warm-up plus three formal samples. Use the sample counts in the raw files for the archived baselines.

The renderer uses the mean from the original samples prior to unit conversion and rounding. The four tables match the supplied evaluation section apart from these two CPU cells:

| Cell | Supplied TeX | From archived samples |
| --- | ---: | ---: |
| QAPCS $k=24$, Eval in seconds | 0.057 | 0.056, from 56.4975197 ms |
| WHIR $k=28$, proof in KiB | 640.0 | 639.9, from 639.9453125 KiB of opening payload |

For the second cell, 640.0 is the rounding of opening **plus** the 32 B commitment. The CPU PCS table uses the opening payload throughout. This release keeps the unrounded measurements and reports the values generated consistently from those payloads.

The CPU ERA row measures the author's revised **generic Interleaved IOPP**, over secp256k1 scalar with fourfold repetition, at an initial rate below 1/4. It uses 836, 836, 836 and 816 draws at $k=22,24,26,28$. The 100-bit query model assumes the external numerical distance. These are the ERA 32-thread rerun measurements. The archived 8/16-thread run is kept for provenance. A complete ERA code-switching PCS with a terminal folding PCS has a different transcript and budget.

WHIR uses Goldilocks with quadratic-extension challenges and its native round-by-round estimator at the recorded PoW cap. The separate BaseFold baseline uses Mersenne127 rate 1/2, the restored original commitment path, 575/616/661/712 Khatam-calibrated paths, and a two-variable terminal. QAPCS, Brakedown, BrakingBase, and QAFold use their own archived Mersenne127 profiles. Their query counts and conditional scopes are recorded in [the parameter ledger](../security/security_parameters.csv) and in the associated raw sample files. TensorZKP-derived rows use BabyBear degree eight, rate-half Spielman encoding and SHA-256. The table uses the exclusive resident samples and their own native-field calibration. These security models should be cited with their corresponding measurements.

The GPU manuscript table stops at $2^{28}$ because its condition is device residency for both implementations. The archived $2^{30}$ D3 and TensorZKP rows are host-backed supplemental data. The original resident failure is recorded in [pcs_gpu_failures.csv](../data/raw/pcs_gpu_failures.csv). The diagnostic breakdown reports DP23 even where a D3 result exists at the same size. No WHT cost was inferred from a different protocol or filled in for a missing measurement.
