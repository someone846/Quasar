//! CPU-executable protocol compatibility tests for the GPU dispatch boundary.
//! This reference backend is deliberately NOT a GPU benchmark or CUDA test.
use plonkish_backend::{
    pcs::multilinear::{
        evaluate_over_foldable_domain, interpolate_over_boolean_hypercube_with_copy,
        quasar::{self, QAParams},
        quasar_gpu::{
            self, Digest, DigestTree, Instruction, ProverBackend, SumcheckSession, VectorOp,
        },
        Type2Polynomial,
    },
    util::{
        arithmetic::Field,
        hash::{Blake2s, FixedOutputReset, Hash, Output, Update},
        new_fields::Mersenne127 as F,
        transcript::{Blake2sTranscript, InMemoryTranscript},
    },
};
use rand_chacha::{rand_core::SeedableRng, ChaCha8Rng};
use std::{
    collections::BTreeSet,
    io::Cursor,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

#[derive(Default)]
struct Reference {
    calls: Mutex<BTreeSet<&'static str>>,
    fail: AtomicBool,
}
impl Reference {
    fn call(&self, name: &'static str) -> Result<(), String> {
        self.calls.lock().unwrap().insert(name);
        if self.fail.load(Ordering::Relaxed) {
            Err("injected device failure".into())
        } else {
            Ok(())
        }
    }
}

fn upper(leaves: &[Digest]) -> DigestTree {
    let mut tree = vec![leaves.to_vec()];
    while tree.last().unwrap().len() > 1 {
        tree.push(
            tree.last()
                .unwrap()
                .chunks_exact(2)
                .map(|p| {
                    let mut hasher = <Blake2s as Hash>::new();
                    hasher.update(&p[0]);
                    hasher.update(&p[1]);
                    hasher.finalize_fixed_reset().as_slice().try_into().unwrap()
                })
                .collect(),
        );
    }
    tree
}

impl ProverBackend for Reference {
    fn vector(&self, op: VectorOp<'_>) -> Result<Vec<F>, String> {
        quasar_gpu::inherit(&None, || {
            Ok(match op {
                VectorOp::Wht(v) => {
                    self.call("wht")?;
                    let mut v = v.to_vec();
                    quasar::wht(&mut v);
                    v
                }
                VectorOp::BitReverse(values) => {
                    self.call("bit_reverse")?;
                    let bits = values.len().ilog2();
                    (0..values.len())
                        .map(|i| values[i.reverse_bits().checked_shr(usize::BITS - bits).unwrap_or(0)])
                        .collect()
                }
                VectorOp::Tensor { point, hadamard } => {
                    self.call("tensor")?;
                    (0..1usize << point.len())
                        .map(|i| {
                            point.iter().enumerate().fold(F::ONE, |acc, (bit, r)| {
                                acc * if i & (1 << bit) == 0 {
                                    if hadamard {
                                        F::ONE
                                    } else {
                                        F::ONE - r
                                    }
                                } else {
                                    if hadamard {
                                        F::ONE - r.double()
                                    } else {
                                        *r
                                    }
                                }
                            })
                        })
                        .collect()
                }
                VectorOp::Mle { values, point } => {
                    self.call("mle")?;
                    vec![quasar::eval_mle_from_evals(values, point)]
                }
                VectorOp::Rows { values, rows, a, b } => {
                    self.call("rows")?;
                    let n = values.len() / rows;
                    [a, b]
                        .into_iter()
                        .flat_map(|weights| {
                            (0..n).map(move |j| {
                                (0..rows).map(|r| values[r * n + j] * weights[r]).sum::<F>()
                            })
                        })
                        .collect()
                }
                VectorOp::Endpoint {
                    message,
                    coefficients,
                    rate,
                } => {
                    self.call("endpoint")?;
                    let params = QAParams {
                        inverse_rate: rate,
                        e: coefficients
                            .chunks(message.len())
                            .map(|v| v.to_vec())
                            .collect(),
                    };
                    let mut output = quasar::qa_encode_codeword_only(message, &params);
                    let mut middle = message.to_vec();
                    quasar::wht(&mut middle);
                    output.extend(middle);
                    output
                }
                VectorOp::Interpolate(values) => {
                    self.call("interpolate")?;
                    let (a, b) = interpolate_over_boolean_hypercube_with_copy(&Type2Polynomial {
                        poly: values.to_vec(),
                    });
                    [a.poly, b.poly].concat()
                }
                VectorOp::Encode {
                    coefficients,
                    table,
                    log_rate,
                } => {
                    self.call("encode")?;
                    evaluate_over_foldable_domain(
                        log_rate,
                        Type2Polynomial {
                            poly: coefficients.to_vec(),
                        },
                        &table.to_vec(),
                        "random".into(),
                    )
                    .poly
                }
                VectorOp::Fold {
                    values,
                    weights,
                    challenge,
                } => {
                    self.call("fold")?;
                    values
                        .chunks_exact(2)
                        .zip(weights)
                        .map(|(v, (x, w))| v[0] + (challenge - x) * (v[1] - v[0]) * w)
                        .collect()
                }
                VectorOp::NativeSumcheck {
                    eq,
                    values,
                    challenge,
                } => {
                    self.call("native_sumcheck")?;
                    let mut eq = eq.to_vec();
                    let mut values = values.to_vec();
                    if let Some(r) = challenge {
                        eq = eq.chunks_exact(2).map(|v| v[0] + r * v[1]).collect();
                        values = values.chunks_exact(2).map(|v| v[0] + r * v[1]).collect();
                    }
                    if eq.len() > 1 {
                        for v in [&mut eq, &mut values] {
                            for pair in v.chunks_exact_mut(2) {
                                pair[1] -= pair[0];
                            }
                        }
                    }
                    let c = if values.len() == 1 {
                        vec![values[0]; 3]
                    } else {
                        let mut c = vec![F::ZERO; 3];
                        for (a, b) in values.chunks_exact(2).zip(eq.chunks_exact(2)) {
                            c[0] += a[0] * b[0];
                            c[1] += a[1] * b[0] + a[0] * b[1];
                            c[2] += a[1] * b[1];
                        }
                        c
                    };
                    [eq, values, c].concat()
                }
                VectorOp::LinearCombination { values, scalars } => {
                    self.call("linear_combination")?;
                    (0..values[0].len())
                        .map(|j| values.iter().zip(scalars).map(|(v, s)| v[j] * s).sum())
                        .collect()
                }
            })
        })
    }
    fn tree(&self, rows: &[&[F]], width: usize) -> Result<DigestTree, String> {
        self.call("tree")?;
        let leaves = (0..rows[0].len() / width)
            .map(|leaf| {
                let mut hasher = <Blake2s as Hash>::new();
                for row in rows {
                    for value in &row[leaf * width..(leaf + 1) * width] {
                        hasher.update_field_element(value);
                    }
                }
                hasher.finalize_fixed_reset().as_slice().try_into().unwrap()
            })
            .collect::<Vec<_>>();
        Ok(upper(&leaves))
    }
    fn upper_tree(&self, leaves: &[Digest]) -> Result<DigestTree, String> {
        self.call("upper")?;
        Ok(upper(leaves))
    }
    fn sumcheck(
        &self,
        tables: &[&[F]],
        ys: &[&[F]],
        _vars: usize,
        ops: &[Instruction],
        constants: &[F],
    ) -> Result<Box<dyn SumcheckSession>, String> {
        self.call("sumcheck")?;
        let mut tables = tables.iter().map(|v| v.to_vec()).collect::<Vec<_>>();
        for y in ys {
            tables.push(self.vector(VectorOp::Tensor {
                point: y,
                hadamard: false,
            })?);
        }
        Ok(Box::new(ReferenceSession {
            tables,
            ops: ops.to_vec(),
            constants: constants.to_vec(),
        }))
    }
}

struct ReferenceSession {
    tables: Vec<Vec<F>>,
    ops: Vec<Instruction>,
    constants: Vec<F>,
}
impl SumcheckSession for ReferenceSession {
    fn round(&mut self, degree: usize) -> Result<Vec<F>, String> {
        Ok((0..=degree)
            .map(|t| {
                let t = F::from(t as u64);
                (0..self.tables[0].len() / 2)
                    .map(|i| {
                        let mut stack = Vec::new();
                        for op in &self.ops {
                            match op.code {
                                0 => {
                                    let v = &self.tables[op.index as usize];
                                    stack.push(v[2 * i] + t * (v[2 * i + 1] - v[2 * i]));
                                }
                                1 => stack.push(self.constants[op.index as usize]),
                                2 | 3 => {
                                    let b = stack.pop().unwrap();
                                    let a = stack.pop().unwrap();
                                    stack.push(if op.code == 2 { a + b } else { a * b });
                                }
                                4 => {
                                    let a = stack.pop().unwrap();
                                    stack.push(-a);
                                }
                                _ => unreachable!(),
                            }
                        }
                        stack[0]
                    })
                    .sum()
            })
            .collect())
    }
    fn bind(&mut self, r: F) -> Result<(), String> {
        for table in &mut self.tables {
            *table = table
                .chunks_exact(2)
                .map(|v| v[0] + r * (v[1] - v[0]))
                .collect();
        }
        Ok(())
    }
    fn finish(&mut self) -> Result<Vec<F>, String> {
        Ok(self.tables.iter().map(|v| v[0]).collect())
    }
}

type Transcript = Blake2sTranscript<Cursor<Vec<u8>>>;

#[test]
fn gpu_dispatch_preserves_full_and_dp23_proofs_byte_for_byte() {
    for (row_k, rows, rate) in [(3, 1, 2), (4, 4, 2), (3, 4, 4)] {
        let mut rng = ChaCha8Rng::seed_from_u64(20261109 + rate as u64);
        let params =
            quasar::setup::<F, Blake2s>(1 << row_k, 1, &mut rng, Some(rows), Some(rate), Some(5));
        let (pp, vp) = quasar::trim::<F, Blake2s>(&params, 1 << row_k, 1);
        let word = (0..rows)
            .map(|_| {
                (0..1 << row_k)
                    .map(|_| F::random(&mut rng))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let z_left = (0..rows.ilog2())
            .map(|_| F::random(&mut rng))
            .collect::<Vec<_>>();
        let z_right = (0..row_k).map(|_| F::random(&mut rng)).collect::<Vec<_>>();
        let mut point = z_right.clone();
        point.extend(&z_left);
        let value = quasar::eval_mle_from_evals(&word.concat(), &point);
        for merged in [false, true] {
            let prove = |gpu: Option<Arc<dyn ProverBackend>>| {
                quasar_gpu::inherit(&gpu, || {
                    let mut tr = Transcript::new(());
                    let comm = quasar::commit_and_write(&pp, &word, &mut tr);
                    if merged {
                        quasar::prove_qabase_open_dp23_merged(
                            &pp,
                            &word,
                            &comm,
                            z_left.clone(),
                            z_right.clone(),
                            value,
                            &mut tr,
                        )
                        .unwrap();
                    } else {
                        quasar::prove_qabase_open_full_two_layer_gkr(
                            &pp,
                            &word,
                            &comm,
                            z_left.clone(),
                            z_right.clone(),
                            value,
                            &mut tr,
                        )
                        .unwrap();
                    }
                    (comm, tr.into_proof())
                })
            };
            let (_, cpu_proof) = prove(None);
            let backend = Arc::new(Reference::default());
            let (comm, gpu_proof) = prove(Some(backend.clone()));
            assert_eq!(
                gpu_proof, cpu_proof,
                "rate={rate}, rows={rows}, merged={merged}"
            );
            let mut tr = Transcript::from_proof((), gpu_proof.as_slice());
            let verified = if merged {
                quasar::verify_qabase_open_dp23_merged(
                    &vp,
                    &comm,
                    z_left.clone(),
                    z_right.clone(),
                    value,
                    &mut tr,
                )
            } else {
                quasar::verify_qabase_open_full_two_layer_gkr(
                    &vp,
                    &comm,
                    z_left.clone(),
                    z_right.clone(),
                    value,
                    &mut tr,
                )
            };
            assert!(verified.unwrap().0);
            let calls = backend.calls.lock().unwrap();
            for name in [
                "tree",
                "endpoint",
                "rows",
                "sumcheck",
                "native_sumcheck",
                "interpolate",
                "encode",
                "fold",
                "linear_combination",
            ] {
                assert!(calls.contains(name), "GPU path missed {name}");
            }
            let mut bad = Transcript::from_proof((), gpu_proof.as_slice());
            let rejection = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if merged {
                    quasar::verify_qabase_open_dp23_merged(
                        &vp,
                        &comm,
                        z_left.clone(),
                        z_right.clone(),
                        value + F::ONE,
                        &mut bad,
                    )
                } else {
                    quasar::verify_qabase_open_full_two_layer_gkr(
                        &vp,
                        &comm,
                        z_left.clone(),
                        z_right.clone(),
                        value + F::ONE,
                        &mut bad,
                    )
                }
            }));
            assert!(!matches!(rejection, Ok(Ok((true, _)))));
        }
    }
}

#[test]
fn backend_scope_is_thread_local_and_restored_on_device_failure() {
    let backend = Arc::new(Reference::default());
    backend.fail.store(true, Ordering::Relaxed);
    let result = quasar_gpu::with_backend(backend, || {
        assert!(quasar_gpu::current().is_some());
        std::thread::spawn(|| assert!(quasar_gpu::current().is_none()))
            .join()
            .unwrap();
        quasar::wht(&mut [F::ONE, F::ONE]);
    });
    assert!(result.is_err());
    assert!(quasar_gpu::current().is_none());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device; run explicitly on the GPU host"]
fn cuda_kernels_match_reference_operations() {
    let gpu = qa_gpu_overlay::quasar_prover::cuda_backend().unwrap();
    let reference = Reference::default();
    let mut rng = ChaCha8Rng::seed_from_u64(0x5090);
    let compare = |op: VectorOp<'_>| {
        let expected = reference.vector(op.clone()).unwrap();
        let actual = gpu.vector(op).unwrap();
        assert_eq!(actual, expected);
    };
    for k in [1, 3, 10, 11] {
        let n = 1 << k;
        let mut values = (0..n).map(|_| F::random(&mut rng)).collect::<Vec<_>>();
        values[0] = -F::ONE;
        values[1] = F::ZERO;
        let point = (0..k).map(|_| F::random(&mut rng)).collect::<Vec<_>>();
        compare(VectorOp::Wht(&values));
        compare(VectorOp::BitReverse(&values));
        compare(VectorOp::Interpolate(&values));
        compare(VectorOp::Mle {
            values: &values,
            point: &point,
        });
        for hadamard in [false, true] {
            compare(VectorOp::Tensor {
                point: &point,
                hadamard,
            });
        }
        for rate in [2, 4] {
            let coefficients = (0..n * (rate - 1))
                .map(|_| F::random(&mut rng))
                .collect::<Vec<_>>();
            compare(VectorOp::Endpoint {
                message: &values,
                coefficients: &coefficients,
                rate,
            });
            let log_rate = rate.ilog2() as usize;
            let table = (0..k + log_rate)
                .map(|level| {
                    (0..1 << level)
                        .map(|_| F::random(&mut rng))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            compare(VectorOp::Encode {
                coefficients: &values,
                table: &table,
                log_rate,
            });
        }
        let weights = (0..n / 2)
            .map(|_| (F::random(&mut rng), F::random(&mut rng)))
            .collect::<Vec<_>>();
        compare(VectorOp::Fold {
            values: &values,
            weights: &weights,
            challenge: F::random(&mut rng),
        });
        let eq = (0..n).map(|_| F::random(&mut rng)).collect::<Vec<_>>();
        let mut initial = gpu
            .vector(VectorOp::NativeSumcheck {
                eq: &eq,
                values: &values,
                challenge: None,
            })
            .unwrap();
        let expected = reference
            .vector(VectorOp::NativeSumcheck {
                eq: &eq,
                values: &values,
                challenge: None,
            })
            .unwrap();
        assert_eq!(initial, expected);
        let mut len = n;
        while len > 1 {
            let eq = &initial[..len];
            let v = &initial[len..2 * len];
            let r = F::random(&mut rng);
            let expected = reference
                .vector(VectorOp::NativeSumcheck {
                    eq,
                    values: v,
                    challenge: Some(r),
                })
                .unwrap();
            let next = gpu
                .vector(VectorOp::NativeSumcheck {
                    eq,
                    values: v,
                    challenge: Some(r),
                })
                .unwrap();
            assert_eq!(next, expected);
            initial = next;
            len >>= 1;
        }
        for rows in [1, 4, 9] {
            let matrix = (0..rows * n)
                .map(|_| F::random(&mut rng))
                .collect::<Vec<_>>();
            let a = (0..rows).map(|_| F::random(&mut rng)).collect::<Vec<_>>();
            let b = a.iter().map(|x| -*x).collect::<Vec<_>>();
            compare(VectorOp::Rows {
                values: &matrix,
                rows,
                a: &a,
                b: &b,
            });
            let refs = matrix.chunks(n).collect::<Vec<_>>();
            compare(VectorOp::LinearCombination {
                values: &refs,
                scalars: &a,
            });
            for width in [1, 2] {
                let expected = reference.tree(&refs, width).unwrap();
                let actual = gpu.tree(&refs, width).unwrap();
                assert_eq!(actual, expected);
                assert_eq!(gpu.upper_tree(&expected[0]).unwrap(), expected);
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device; run explicitly on the GPU host"]
fn cuda_full_commit_open_matches_cpu_proof() {
    use qa_gpu_overlay::quasar_prover::QuasarGpuProver;
    for rate in [2, 4] {
        let k = 6;
        let rows = 4;
        let mut rng = ChaCha8Rng::seed_from_u64(0x5090 + rate as u64);
        let params =
            quasar::setup::<F, Blake2s>(1 << k, 1, &mut rng, Some(rows), Some(rate), Some(8));
        let (pp, vp) = quasar::trim::<F, Blake2s>(&params, 1 << k, 1);
        let word = (0..rows)
            .map(|_| (0..1 << k).map(|_| F::random(&mut rng)).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let left = (0..rows.ilog2())
            .map(|_| F::random(&mut rng))
            .collect::<Vec<_>>();
        let right = (0..k).map(|_| F::random(&mut rng)).collect::<Vec<_>>();
        let mut point = right.clone();
        point.extend(&left);
        let value = quasar::eval_mle_from_evals(&word.concat(), &point);
        let mut gpu = QuasarGpuProver::new(&pp, &word, 2).unwrap();
        for merged in [false, true] {
            let mut cpu_tr = Transcript::new(());
            let cpu_comm = quasar::commit_and_write(&pp, &word, &mut cpu_tr);
            if merged {
                quasar::prove_qabase_open_dp23_merged(
                    &pp,
                    &word,
                    &cpu_comm,
                    left.clone(),
                    right.clone(),
                    value,
                    &mut cpu_tr,
                )
                .unwrap();
            } else {
                quasar::prove_qabase_open_full_two_layer_gkr(
                    &pp,
                    &word,
                    &cpu_comm,
                    left.clone(),
                    right.clone(),
                    value,
                    &mut cpu_tr,
                )
                .unwrap();
            }
            let mut gpu_tr = Transcript::new(());
            let comm = gpu.commit(&pp, &mut gpu_tr).unwrap();
            let root: &Output<Blake2s> = comm.as_ref();
            let cpu_root: &Output<Blake2s> = cpu_comm.as_ref();
            assert_eq!(root, cpu_root);
            assert_eq!(comm.codeword_tree, cpu_comm.codeword_tree);
            gpu.open(
                &pp,
                &comm,
                left.clone(),
                right.clone(),
                value,
                merged,
                &mut gpu_tr,
            )
            .unwrap();
            let proof = gpu_tr.into_proof();
            assert_eq!(proof, cpu_tr.into_proof());
            let mut verifier = Transcript::from_proof((), proof.as_slice());
            let result = if merged {
                quasar::verify_qabase_open_dp23_merged(
                    &vp,
                    &comm,
                    left.clone(),
                    right.clone(),
                    value,
                    &mut verifier,
                )
            } else {
                quasar::verify_qabase_open_full_two_layer_gkr(
                    &vp,
                    &comm,
                    left.clone(),
                    right.clone(),
                    value,
                    &mut verifier,
                )
            };
            assert!(result.unwrap().0);
            gpu.committer.reclaim(comm).unwrap();
        }
    }
}
