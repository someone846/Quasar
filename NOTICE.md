# Source and data notices

The Quasar implementation, release scripts, benchmark data compilation and documentation are distributed under the repository's [MIT license](LICENSE). [LICENSE-MIT](LICENSE-MIT) reproduces the notice carried by the original Quasar repository. Quasar extends [plonkish_basefold](https://github.com/hadasz/plonkish_basefold), based on [plonkish](https://github.com/han0110/plonkish), and retains their work in the shared backend.

The copied [plonky2_util](plonkish/plonky2_util/) sources retain their upstream MIT and Apache-2.0 license files. The shared BaseFold library includes binary-code tools from Binius. The original Irreducible Inc. copyright headers are retained in the two copied files, and the [Binius Apache-2.0 license](LICENSES/Binius-Apache-2.0.txt) accompanies them. The copied Halo2 MSM code retains its source reference and is accompanied by [MIT](LICENSES/Halo2-MIT.txt) and [Apache-2.0](LICENSES/Halo2-Apache-2.0.txt) texts.

The lockfile pins the external Rust crates. Cargo fetches those crates from their public upstreams and they retain their respective licenses. The repository contains no CUDA SDK or proprietary driver code. Build scripts use the installed toolkit and link the local runtime.

Benchmark measurements are generated from synthetic inputs. The baseline tables ship numerical observations from runs of BaseFold, Brakedown, QAPCS, BrakingBase, QAFold, ERA, WHIR and a TensorZKP-derived port. The archived numbers do not carry any of these baseline implementations. See the [measurement audit](docs/manuscript-audit.md) for attribution and profile details.
