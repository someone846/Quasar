//! Commit + complete opening benchmark. All online CPU/GPU work and transfers
//! are included; setup and claimed-value computation are reported/excluded.
use plonkish_backend::{
    pcs::multilinear::{

        quasar::{
            self, QABaseCommitment, QABaseOpenTimings, QABaseProverParams, QABaseSecurityConfig,
            QABaseVerifierParams,
        },
        quasar_gpu::ProverBackend,
    },
    util::{
        arithmetic::Field,
        hash::Blake2s,
        new_fields::Mersenne127 as F,
        transcript::{FieldTranscript, InMemoryTranscript, Keccak256Transcript},
    },
    Error,
};
use qa_gpu_overlay::quasar_prover::{OpeningAcceleration, QuasarGpuProver};
use rand_chacha::{rand_core::SeedableRng, ChaCha20Rng, ChaCha8Rng};
use std::{
    env,
    fs::{self, File},
    io::{Cursor, Write},
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Barrier,
    },
    time::{Duration, Instant},
};

type Transcript = Keccak256Transcript<Cursor<Vec<u8>>>;

#[cfg(feature = "cuda")]
fn cuda_profile(start: bool) -> Result<(), String> {
    unsafe extern "C" {
        fn cudaProfilerStart() -> i32;
        fn cudaProfilerStop() -> i32;
    }
    // CUDA's profiler API takes no pointers and is scoped to the active context.
    let status = unsafe { if start { cudaProfilerStart() } else { cudaProfilerStop() } };
    if status != 0 {
        return Err(format!("CUDA profiler API returned status {status}"));
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn cuda_profile(_: bool) -> Result<(), String> {
    Err("CUDA profiling requires the cuda feature".into())
}
struct Args {
    k: usize,
    log_rows: usize,
    rate: usize,
    threads: usize,
    warmups: usize,
    samples: usize,
    batch_rows: usize,
    batch_size: usize,
    inflight: usize,
    gpu: bool,
    gpu_opening_acceleration: OpeningAcceleration,
    merged: bool,
    check_cpu: bool,
    explicit: Option<[usize; 4]>,
    output: PathBuf,
}
impl Default for Args {
    fn default() -> Self {
        Self {
            k: 20,
            log_rows: 6,
            rate: 2,
            threads: 32,
            warmups: 1,
            samples: 5,
            batch_rows: 64,
            batch_size: 1,
            inflight: 2,
            gpu: true,
            gpu_opening_acceleration: OpeningAcceleration::Full,
            merged: true,
            check_cpu: false,
            explicit: None,
            output: "qa_gpu_overlay/results/quasar_gpu.csv".into(),
        }
    }
}
fn args() -> Result<Args, String> {
    let mut cfg = Args::default();
    let mut args = env::args().skip(1);
    while let Some(name) = args.next() {
        if name == "--check-cpu" {
            cfg.check_cpu = true;
            continue;
        }
        if name == "--gpu-opening-resident-rows" {
            cfg.gpu_opening_acceleration = OpeningAcceleration::ResidentRows;
            continue;
        }
        if name == "--gpu-opening-endpoint" {
            cfg.gpu_opening_acceleration = OpeningAcceleration::Endpoint;
            continue;
        }
        if name == "--help" || name == "-h" {
            println!("quasar_gpu --backend cpu|gpu --opening full|dp23 --total-k 25 --log-rows 6 --inverse-rate 2 --threads 32 --warmups 1 --samples 5 --gpu-batch-rows 64 --output PATH [--check-cpu] [--batch-size 8 --inflight 2]\nUses Mersenne127. Pass --explicit-parameters QA_Q,TAIL_LOG_RATE,TAIL_Q,TERMINAL_LOG for DP23 candidate parameters. CPU verification is timed separately. No CPU fallback in GPU mode. Batch mode reports wall-clock throughput, excluding setup/warmup/verification.");
            std::process::exit(0);
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {name}"))?;
        let number = || {
            value
                .parse::<usize>()
                .map_err(|_| format!("invalid number for {name}"))
        };
        match name.as_str() {
            "--explicit-parameters" => {
                let values = value
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()
                    .map_err(|_| "invalid explicit Quasar parameters")?;
                cfg.explicit = Some(values.try_into().map_err(|_| "expected four parameters: QA queries, BaseFold log inverse rate, BaseFold queries, terminal log")?);
            }
            "--total-k" => cfg.k = number()?,
            "--log-rows" => cfg.log_rows = number()?,
            "--inverse-rate" => cfg.rate = number()?,
            "--threads" => cfg.threads = number()?,
            "--warmups" => cfg.warmups = number()?,
            "--samples" => cfg.samples = number()?,
            "--gpu-batch-rows" => cfg.batch_rows = number()?,
            "--output" => cfg.output = value.into(),
            "--batch-size" => cfg.batch_size = number()?,
            "--inflight" => cfg.inflight = number()?,
            "--backend" => {
                cfg.gpu = match value.as_str() {
                    "gpu" => true,
                    "cpu" => false,
                    _ => return Err("backend must be cpu or gpu".into()),
                }
            }
            "--opening" => {
                cfg.merged = match value.as_str() {
                    "full" => false,
                    "dp23" => true,
                    _ => return Err("opening must be full or dp23".into()),
                }
            }
            _ => return Err(format!("unknown argument {name}")),
        }
    }
    if cfg.k >= usize::BITS as usize
        || cfg.log_rows >= cfg.k
        || cfg.rate < 2
        || !cfg.rate.is_power_of_two()
        || cfg.samples == 0
        || cfg.threads == 0
        || cfg.batch_rows == 0
        || cfg.batch_size == 0
        || cfg.inflight == 0
    {
        return Err("invalid dimensions/repetitions/thread count".into());
    }
    if cfg.explicit.is_some() && (!cfg.merged || cfg.batch_size != 1) {
        return Err("explicit security parameters require DP23 single-opening mode".into());
    }
    if cfg.gpu_opening_acceleration != OpeningAcceleration::Full && (!cfg.gpu || !cfg.merged || cfg.batch_size != 1) {
        return Err("selective GPU opening requires standalone GPU DP23 mode".into());
    }
    Ok(cfg)
}

fn bind_statement(tr: &mut Transcript, left: &[F], right: &[F], value: F) -> Result<(), Error> {
    tr.common_field_elements(left)?;
    tr.common_field_elements(right)?;
    tr.common_field_element(&value)
}
fn cpu_proof(
    pp: &QABaseProverParams<F, Blake2s>,
    word: &Vec<Vec<F>>,
    left: &[F],
    right: &[F],
    value: F,
    merged: bool,
) -> Result<
    (
        QABaseCommitment<F, Blake2s>,
        Vec<u8>,
        Duration,
        Duration,
        Option<QABaseOpenTimings>,
    ),
    Error,
> {
    let mut tr = Transcript::new(());
    bind_statement(&mut tr, left, right, value)?;
    let start = Instant::now();
    let comm = quasar::commit_and_write(pp, word, &mut tr);
    let commit = start.elapsed();
    let start = Instant::now();
    let timings = if merged {
        let (_, timings) = quasar::prove_qabase_open_dp23_merged_profiled(
            pp,
            word,
            &comm,
            left.to_vec(),
            right.to_vec(),
            value,
            &mut tr,
        )?;
        Some(timings)
    } else {
        quasar::prove_qabase_open_full_two_layer_gkr(
            pp,
            word,
            &comm,
            left.to_vec(),
            right.to_vec(),
            value,
            &mut tr,
        )?;
        None
    };
    Ok((comm, tr.into_proof(), commit, start.elapsed(), timings))
}
fn verify<C: Send + Sync>(
    vp: &QABaseVerifierParams<F, Blake2s>,
    comm: &QABaseCommitment<F, Blake2s, C>,
    proof: &[u8],
    left: &[F],
    right: &[F],
    value: F,
    merged: bool,
) -> Result<Duration, Error> {
    let start = Instant::now();
    let mut tr = Transcript::from_proof((), proof);
    bind_statement(&mut tr, left, right, value)?;
    let (ok, _) = if merged {
        quasar::verify_qabase_open_dp23_merged(
            vp,
            comm,
            left.to_vec(),
            right.to_vec(),
            value,
            &mut tr,
        )?
    } else {
        quasar::verify_qabase_open_full_two_layer_gkr(
            vp,
            comm,
            left.to_vec(),
            right.to_vec(),
            value,
            &mut tr,
        )?
    };
    if !ok {
        return Err(Error::InvalidPcsOpen(
            "Quasar verifier rejected GPU proof".into(),
        ));
    }
    Ok(start.elapsed())
}
fn protocol<T>(result: Result<T, Error>) -> Result<T, String> {
    result.map_err(|e| format!("{e:?}"))
}

struct BatchProof {
    proof: Vec<u8>,
    comm: QABaseCommitment<F, Blake2s, ()>,
    commit: Duration,
    open: Duration,
}
fn batch(
    cfg: &Args,
    pp: &QABaseProverParams<F, Blake2s>,
    vp: &QABaseVerifierParams<F, Blake2s>,
    word: &Vec<Vec<F>>,
    left: &[F],
    right: &[F],
    value: F,
    setup_ms: f64,
) -> Result<(), String> {
    let workers = cfg.inflight.min(cfg.batch_size);
    let mut csv = File::create(&cfg.output).map_err(|e| e.to_string())?;
    writeln!(csv,"backend,device,total_k,log_rows,inverse_rate,opening,threads,gpu_batch_rows,warmups,batch_size,inflight,sample,setup_ms,batch_wall_ms,proofs_per_second,total_commit_work_ms,total_open_work_ms,total_verify_ms,proof_bytes").map_err(|e|e.to_string())?;
    for sample in 0..cfg.samples {
        let barrier = Arc::new(Barrier::new(workers + 1));
        let next = AtomicUsize::new(0);
        let (proofs, elapsed, device) = std::thread::scope(|scope| -> Result<_, String> {
            let mut handles = Vec::new();
            for _ in 0..workers {
                let barrier = barrier.clone();
                let next = &next;
                handles.push(
                    scope.spawn(move || -> Result<(Vec<BatchProof>, String), String> {
                        // Each in-flight proof owns streams/workspace. Device
                        // allocations and warmups finish before the timing barrier.
                        let mut gpu = match if cfg.gpu {
                            QuasarGpuProver::new(pp, word, cfg.batch_rows).map(Some)
                        } else {
                            Ok(None)
                        } {
                            Ok(gpu) => gpu,
                            Err(error) => {
                                barrier.wait();
                                barrier.wait();
                                return Err(error);
                            }
                        };
                        let device = if let Some(gpu) = &gpu {
                            gpu.committer
                                .device_name()
                                .unwrap_or_else(|_| "CUDA".into())
                        } else {
                            "CPU".into()
                        };
                        let mut generate = || -> Result<BatchProof, String> {
                            if let Some(gpu) = &mut gpu {
                                let mut tr = Transcript::new(());
                                protocol(bind_statement(&mut tr, left, right, value))?;
                                let start = Instant::now();
                                let comm = protocol(gpu.commit(pp, &mut tr))?;
                                let commit = start.elapsed();
                                let start = Instant::now();
                                protocol(gpu.open(
                                    pp,
                                    &comm,
                                    left.to_vec(),
                                    right.to_vec(),
                                    value,
                                    cfg.merged,
                                    &mut tr,
                                ))?;
                                let open = start.elapsed();
                                let proof = tr.into_proof();
                                let public = comm.verifier_only();
                                gpu.committer.reclaim(comm)?;
                                Ok(BatchProof {
                                    proof,
                                    comm: public,
                                    commit,
                                    open,
                                })
                            } else {
                                let (comm, proof, commit, open, _) =
                                    protocol(cpu_proof(pp, word, left, right, value, cfg.merged))?;
                                Ok(BatchProof {
                                    proof,
                                    comm: comm.verifier_only(),
                                    commit,
                                    open,
                                })
                            }
                        };
                        let warmed = (|| {
                            for _ in 0..cfg.warmups {
                                let p = generate()?;
                                protocol(verify(
                                    vp, &p.comm, &p.proof, left, right, value, cfg.merged,
                                ))?;
                            }
                            Ok::<_, String>(())
                        })();
                        barrier.wait();
                        barrier.wait();
                        warmed?;
                        let mut proofs = Vec::new();
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            if index >= cfg.batch_size {
                                break;
                            }
                            proofs.push(generate()?);
                        }
                        Ok((proofs, device))
                    }),
                );
            }
            barrier.wait();
            // A second barrier keeps every prover stopped until AFTER the
            // timer starts; no worker can hide initial work before the clock.
            let online = Instant::now();
            barrier.wait();
            let mut proofs = Vec::new();
            let mut device = String::new();
            for handle in handles {
                let (result, name) = handle.join().map_err(|_| "batch worker panicked")??;
                proofs.extend(result);
                device = name;
            }
            let elapsed = online.elapsed();
            Ok((proofs, elapsed, device))
        })?;
        if proofs.len() != cfg.batch_size {
            return Err("batch returned the wrong number of proofs".into());
        }
        let mut verify_time = Duration::ZERO;
        let mut commit = Duration::ZERO;
        let mut open = Duration::ZERO;
        let mut bytes = 0;
        let reference = if cfg.check_cpu {
            Some(protocol(cpu_proof(pp, word, left, right, value, cfg.merged))?.1)
        } else {
            None
        };
        for p in proofs {
            verify_time += protocol(verify(
                vp, &p.comm, &p.proof, left, right, value, cfg.merged,
            ))?;
            if let Some(r) = &reference {
                if r != &p.proof {
                    return Err("batch CPU/GPU proof bytes differ".into());
                }
            }
            commit += p.commit;
            open += p.open;
            bytes += p.proof.len();
        }
        let throughput = cfg.batch_size as f64 / elapsed.as_secs_f64();
        let ms = |d: Duration| d.as_secs_f64() * 1000.;
        writeln!(
            csv,
            "{},\"{}\",{},{},{},{},{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{}",
            if cfg.gpu { "gpu" } else { "cpu" },
            device,
            cfg.k,
            cfg.log_rows,
            cfg.rate,
            if cfg.merged { "dp23" } else { "full" },
            cfg.threads,
            cfg.batch_rows,
            cfg.warmups,
            cfg.batch_size,
            workers,
            sample,
            setup_ms,
            ms(elapsed),
            throughput,
            ms(commit),
            ms(open),
            ms(verify_time),
            bytes
        )
        .map_err(|e| e.to_string())?;
        csv.flush().map_err(|e| e.to_string())?;
        println!("batch sample={sample} proofs={} inflight={workers} wall_ms={:.3} proofs_per_second={throughput:.3}",cfg.batch_size,ms(elapsed));
    }
    Ok(())
}
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = args()?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.threads)
        .build_global()?;
    let setup_start = Instant::now();
    let mut rng = ChaCha8Rng::seed_from_u64(0x515541534152);
    let security = QABaseSecurityConfig {
        total_log_size: cfg.k,
        log_rows: cfg.log_rows,
        inverse_rate: cfg.rate,
        field_bits: 127,
        security_bits: 100,
        distance_failure_bits: 100,
    };
    let params = if let Some([qa_queries, tail_rate, tail_queries, terminal]) = cfg.explicit {
        if qa_queries == 0 {
            return Err("QA query count must be positive".into());
        }
        quasar::setup_with_basefold_parameters::<F, Blake2s>(
            security.row_size(),
            security.num_rows(),
            cfg.rate,
            qa_queries,
            tail_rate,
            tail_queries,
            terminal,
            ChaCha20Rng::from_entropy(),
        )
        .map_err(|error| format!("{error:?}"))?
    } else {
        quasar::setup_from_security_config::<F, Blake2s>(&security, &mut rng)
    };
    let (pp, vp) = quasar::trim::<F, Blake2s>(&params, security.row_size(), 1);
    let tail_pp = pp.basefold_prover_param.benchmark_parameters();
    let tail_vp = vp.basefold_verifier_param.benchmark_parameters();
    assert_eq!(tail_pp, tail_vp);
    assert_eq!(pp.num_queries, vp.num_queries);
    if let Some([qa_queries, tail_rate, tail_queries, terminal]) = cfg.explicit {
        assert_eq!(pp.num_queries, qa_queries);
        assert_eq!(tail_pp, (tail_rate, tail_queries, terminal));
    }
    println!(
        "actual parameters: qa_queries={} basefold_log_rate={} basefold_queries={} terminal_log={}",
        pp.num_queries, tail_pp.0, tail_pp.1, tail_pp.2
    );
    let pcs_setup_ms = setup_start.elapsed().as_secs_f64() * 1000.;
    drop(params);
    let word = (0..security.num_rows())
        .map(|_| {
            (0..security.row_size())
                .map(|_| F::random(&mut rng))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let left = (0..cfg.log_rows)
        .map(|_| F::random(&mut rng))
        .collect::<Vec<_>>();
    let right = (0..security.row_log_size())
        .map(|_| F::random(&mut rng))
        .collect::<Vec<_>>();
    let mut point = right.clone();
    point.extend(&left);
    let value = quasar::eval_mle_from_evals(&word.concat(), &point);
    if let Some(parent) = cfg.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    if cfg.batch_size > 1 {
        return batch(
            &cfg,
            &pp,
            &vp,
            &word,
            &left,
            &right,
            value,
            setup_start.elapsed().as_secs_f64() * 1000.,
        )
        .map_err(Into::into);
    }
    let device_setup = Instant::now();
    let mut gpu = if cfg.gpu {
        let mut prover = QuasarGpuProver::new(&pp, &word, cfg.batch_rows)?;
        prover.set_opening_acceleration(cfg.gpu_opening_acceleration);
        Some(prover)
    } else {
        None
    };
    let setup_ms = pcs_setup_ms + device_setup.elapsed().as_secs_f64() * 1000.;
    let device = if let Some(gpu) = &gpu {
        gpu.committer.device_name()?
    } else {
        "CPU".into()
    };
    println!(
        "backend={} device={} total_k={} rows={} inverse_rate={} queries={} setup_ms={setup_ms:.3}",
        if cfg.gpu { "gpu" } else { "cpu" },
        device,
        cfg.k,
        security.num_rows(),
        cfg.rate,
        pp.num_queries
    );
    let reference = if cfg.check_cpu {
        Some(protocol(cpu_proof(&pp, &word, &left, &right, value, cfg.merged))?.1)
    } else {
        None
    };
    if let Some(parent) = cfg.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut csv = File::create(&cfg.output)?;
    let mut opening_csv = if cfg.merged {
        let mut file = File::create(cfg.output.with_extension("opening.csv"))?;
        writeln!(file, "device,log_n,sample,row_combine_ms,qa_endpoint_encode_ms,basefold_commit_ms,degree3_sumcheck_ms,degree2_sumcheck_ms,column_queries_ms,column_multiproof_nested_ms,claim_prepare_ms,basefold_open_ms,other_ms,open_ms")?;
        Some(file)
    } else {
        None
    };
    writeln!(csv,"backend,device,total_k,log_rows,inverse_rate,field_bits,queries,basefold_log_inv_rate,basefold_queries,basefold_terminal_log,opening,threads,gpu_batch_rows,warmups,samples,sample,setup_ms,commit_ms,open_ms,prover_ms,verify_ms,commitment_bytes,proof_bytes,total_proof_bytes,commit_h2d_ms,commit_input_d2d_ms,commit_first_wht_ms,commit_scaling_ms,commit_second_wht_ms,commit_assemble_ms,commit_merkle_gpu_ms,commit_tree_d2h_ms,commit_total_cuda_ms,commit_outside_cuda_events_ms,commit_tree_host_alloc_ms,commit_tree_ffi_wall_ms,commit_tree_leaf_copy_ms,commit_tree_decode_ms")?;
    let capture = env::var("QUASAR_CUDA_CAPTURE").ok();
    for i in 0..cfg.warmups + cfg.samples {
        let (proof, commit, open, verification, profile) = if let Some(gpu) = &mut gpu {
            let mut tr = Transcript::new(());
            protocol(bind_statement(&mut tr, &left, &right, value))?;
            let capture_this = i == cfg.warmups;
            if capture_this && capture.as_deref() == Some("commit") { cuda_profile(true)?; }
            let start = Instant::now();
            let comm = protocol(gpu.commit(&pp, &mut tr))?;
            let commit = start.elapsed();
            if capture_this && capture.as_deref() == Some("commit") { cuda_profile(false)?; }
            if capture_this && capture.as_deref() == Some("open") { cuda_profile(true)?; }
            let start = Instant::now();
            let (_, profile) = protocol(gpu.open_profiled(
                &pp,
                &comm,
                left.clone(),
                right.clone(),
                value,
                cfg.merged,
                &mut tr,
            ))?;
            let open = start.elapsed();
            if capture_this && capture.as_deref() == Some("open") { cuda_profile(false)?; }
            let proof = tr.into_proof();
            let verification =
                protocol(verify(&vp, &comm, &proof, &left, &right, value, cfg.merged))?;
            gpu.committer.reclaim(comm)?;
            (proof, commit, open, verification, profile)
        } else {
            let (comm, proof, commit, open, profile) =
                protocol(cpu_proof(&pp, &word, &left, &right, value, cfg.merged))?;
            let verification =
                protocol(verify(&vp, &comm, &proof, &left, &right, value, cfg.merged))?;
            (proof, commit, open, verification, profile)
        };
        if let Some(reference) = &reference {
            assert_eq!(&proof, reference, "CPU/GPU proof bytes differ");
        }
        if i < cfg.warmups {
            continue;
        }
        let sample = i - cfg.warmups;
        let ms = |d: Duration| d.as_secs_f64() * 1000.;
        if let (Some(file), Some(p)) = (&mut opening_csv, profile) {
            let accounted = p.row_combine
                + p.endpoint_encode
                + p.basefold_commit
                + p.gkr_sumcheck
                + p.column_sumcheck
                + p.column_queries
                + p.claim_prepare
                + p.basefold_open;
            let other = open
                .checked_sub(accounted)
                .ok_or("opening stage timers overlap")?;
            writeln!(
                file,
                "{},{},{sample},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                if cfg.gpu { "GPU" } else { "CPU" },
                cfg.k,
                ms(p.row_combine),
                ms(p.endpoint_encode),
                ms(p.basefold_commit),
                ms(p.gkr_sumcheck),
                ms(p.column_sumcheck),
                ms(p.column_queries),
                ms(p.column_multiproof),
                ms(p.claim_prepare),
                ms(p.basefold_open),
                ms(other),
                ms(open)
            )?;
            file.flush()?;
        }
        let opening_len = proof
            .len()
            .checked_sub(32)
            .ok_or("missing commitment digest")?;
        let t = gpu
            .as_ref()
            .map(|gpu| gpu.last_commit_timing().clone())
            .unwrap_or_default();
        writeln!(csv,"{},\"{}\",{},{},{},127,{},{},{},{},{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",if cfg.gpu{"gpu"}else{"cpu"},device,cfg.k,cfg.log_rows,cfg.rate,pp.num_queries,tail_pp.0,tail_pp.1,tail_pp.2,if cfg.merged{"dp23"}else{"full"},cfg.threads,cfg.batch_rows,cfg.warmups,cfg.samples,sample,setup_ms,ms(commit),ms(open),ms(commit+open),ms(verification),proof.len()-opening_len,opening_len,proof.len(),t.host_to_device_ms,t.device_input_copy_ms,t.first_wht_ms,t.scaling_ms,t.second_wht_ms,t.assemble_ms,t.column_hash_ms,t.digest_device_to_host_ms,t.total_cuda_ms,ms(commit)-t.total_cuda_ms,ms(t.full_tree_host_alloc),ms(t.full_tree_ffi_wall),ms(t.full_tree_leaf_copy),ms(t.full_tree_decode))?;
        csv.flush()?;
        println!("sample={sample} commit_ms={:.3} open_ms={:.3} prover_ms={:.3} verify_ms={:.3} proof_bytes={}",ms(commit),ms(open),ms(commit+open),ms(verification),proof.len());
    }
    if let Some(gpu) = gpu {
        println!(
            "GPU kernel scopes (includes warmups): {:?}",
            gpu.backend.stats()
        );
    }
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
