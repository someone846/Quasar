//! End-to-end non-ZK verifiable matrix-multiplication benchmark.
//!
//! Intended path:
//!
//!     benchmark/benches/matmul_bench.rs
//!
//! This benchmark evaluates
//!
//!     C = A * B,
//!
//! through the standard multilinear/sumcheck reduction
//!
//!     C~(r_x, r_z) = sum_y A~(r_x, y) B~(y, r_z),
//!
//! followed by three multilinear PCS openings.  The application layer is the
//! same for every PCS.  Only the commitment/opening backend changes.
//!
//! Sweep convention
//! ----------------
//! `--k 20..=30` means that the *largest committed MLE*, B, contains 2^k field
//! elements.  We fix m = 32 and choose n,p with n*p = 2^k.  For even k we use
//! p=4n; for odd k we use p=2n.  Thus k=26 gives the natural transformer-style
//! shape
//!
//!     A : 32 x 4096
//!     B : 4096 x 16384
//!     C : 32 x 16384.
//!
//! To make the complete 20--30 sweep practical without spending O(mnp) time
//! merely constructing C, the driver generates a dense rank-one valid product:
//!
//!     A = u v^T,  B = s w^T,  C = <v,s> u w^T.
//!
//! This structure is used only to construct a correct witness.  The benchmarked
//! prover does not exploit the rank-one form: it receives materialized dense
//! evaluation tables and performs the same generic partial-MLE reductions,
//! sumcheck, commitments, and openings as for an arbitrary dense matrix.
//!
//! Timing convention
//! -----------------
//! Input generation and PCS setup/trim are excluded.  Every backend's commit
//! starts from the original dense evaluation tables and includes input copies,
//! PCS-specific matrix/layout preparation, encoding, and Merkle construction.
//! Quasar's row matrix is rebuilt inside each sample's commit timer, matching
//! QAFold's timed input copy and column extraction.  Prover total is
//!
//!     commitments(A,B,C)
//!       + application partial-MLE reduction
//!       + degree-2 sumcheck
//!       + PCS openings(A,B,C).
//!
//! Verifier total is sumcheck verification plus the three PCS verifications.
//! With at least five executions, the first two are warmups and reported times
//! average the remaining executions; otherwise all executions are averaged.
//!
//! Run this CPU benchmark with `cargo bench -p benchmark --bench matmul_bench -- --help`.
mod matmul_common;

use matmul_common::{
    application_points, build_evals, parse_exp_list, prove_product_sumcheck, seed32,
    verify_product_sumcheck, AppPrepared, BenchField, MatmulShape,
};
use plonkish_backend::{
    pcs::{
        multilinear::{
            quasar::{
                commit_and_write as quasar_commit_and_write, prove_qabase_open_dp23_merged,
                qabase_distance_lower_bound, qabase_queries_from_distance,
                qabase_split_evaluation_point, setup as quasar_setup,
                setup_with_basefold_parameters, trim as quasar_trim,
                verify_qabase_open_dp23_merged, QABaseCommitment, QABaseProverParams,
                QABaseVerifierParams,
            },
        },
    },
    poly::{multilinear::MultilinearPolynomial, Polynomial},
    util::{
        arithmetic::{Field, PrimeField},
        hash::{Blake2s, Hash, Output},
        transcript::{
            Keccak256Transcript, FieldTranscript, InMemoryTranscript, Transcript, TranscriptRead,
            TranscriptWrite,
        },
    },
};

use rand_chacha::{rand_core::SeedableRng, ChaCha8Rng};
use rayon::{current_num_threads, prelude::*, ThreadPoolBuilder};
use std::{
    env,
    fs::{create_dir_all, File, OpenOptions},
    hint::black_box,
    io::{Cursor, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

type BenchHash = Blake2s;
type BenchTranscript = Keccak256Transcript<Cursor<Vec<u8>>>;

const DEFAULT_K_START: usize = 20;
const DEFAULT_K_END: usize = 30;
const DEFAULT_SAMPLES: usize = 5;
const DEFAULT_THREADS: usize = 32;
const DEFAULT_LOG_M: usize = 5; // m = 32
                                // Quasar and QAFold deliberately use independent code-switching parameters.
                                // With 256 rows, Quasar folds eight variables before entering BaseFold.
const DEFAULT_QUASAR_LOG_ROWS: usize = 8;
const DEFAULT_INVERSE_RATE: usize = 2;
const DEFAULT_FIELD_BITS: usize = 127;
const DEFAULT_SECURITY: usize = 100;
const DEFAULT_DISTANCE_FAILURE: usize = 100;
const DEFAULT_SEED: u8 = 113;
const HASH_BYTES: usize = 32;

// -----------------------------------------------------------------------------
// Concrete PCS parameters matching the paper comparison.
// -----------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Args {
    k_values: Vec<usize>,
    samples: usize,
    threads: usize,
    log_m: usize,
    square_inner: bool,
    quasar_profile: Vec<[usize; 3]>,
    quasar_log_rows: usize,
    inverse_rate: usize,
    field_bits: usize,
    security_bits: usize,
    distance_failure_bits: usize,
    seed: u8,
    output: PathBuf,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            k_values: (DEFAULT_K_START..=DEFAULT_K_END).collect(),
            samples: DEFAULT_SAMPLES,
            threads: DEFAULT_THREADS,
            log_m: DEFAULT_LOG_M,
            square_inner: false,
            quasar_profile: Vec::new(),
            quasar_log_rows: DEFAULT_QUASAR_LOG_ROWS,
            inverse_rate: DEFAULT_INVERSE_RATE,
            field_bits: DEFAULT_FIELD_BITS,
            security_bits: DEFAULT_SECURITY,
            distance_failure_bits: DEFAULT_DISTANCE_FAILURE,
            seed: DEFAULT_SEED,
            output: PathBuf::from("./bench_data/matmul/matmul_20_30.csv"),
        }
    }
}

impl Args {
    fn parse() -> Self {
        let mut cfg = Self::default();
        let argv = env::args().collect::<Vec<_>>();
        let mut i = 1usize;

        while i < argv.len() {
            match argv[i].as_str() {
                "--bench" => {
                    if i + 1 < argv.len() && !argv[i + 1].starts_with('-') {
                        i += 1;
                    }
                }
                "--k" | "--total-k" => {
                    i += 1;
                    cfg.k_values = parse_exp_list(argv.get(i).expect("missing --k value"));
                }
                "--samples" => {
                    i += 1;
                    cfg.samples = argv[i].parse().expect("invalid --samples");
                }
                "--threads" => {
                    i += 1;
                    cfg.threads = argv[i].parse().expect("invalid --threads");
                }
                "--log-m" => {
                    i += 1;
                    cfg.log_m = argv[i].parse().expect("invalid --log-m");
                }
                "--square-inner" => cfg.square_inner = true,
                "--quasar-profile" => {
                    i += 1;
                    cfg.quasar_profile = argv[i]
                        .split(',')
                        .map(|profile| {
                            let values = profile
                                .split(':')
                                .map(|x| x.parse().expect("invalid Quasar profile value"))
                                .collect::<Vec<_>>();
                            values
                                .try_into()
                                .expect("expected LOG_N:QA_QUERIES:BASEFOLD_QUERIES")
                        })
                        .collect();
                }
                "--quasar-log-rows" => {
                    i += 1;
                    cfg.quasar_log_rows = argv[i].parse().expect("invalid --quasar-log-rows");
                }
                "--inverse-rate" => {
                    i += 1;
                    cfg.inverse_rate = argv[i].parse().expect("invalid --inverse-rate");
                }
                "--field-bits" => {
                    i += 1;
                    cfg.field_bits = argv[i].parse().expect("invalid --field-bits");
                }
                "--security" => {
                    i += 1;
                    cfg.security_bits = argv[i].parse().expect("invalid --security");
                }
                "--distance-failure" => {
                    i += 1;
                    cfg.distance_failure_bits =
                        argv[i].parse().expect("invalid --distance-failure");
                }
                "--seed" => {
                    i += 1;
                    cfg.seed = argv[i].parse().expect("invalid --seed");
                }
                "--output" => {
                    i += 1;
                    cfg.output = PathBuf::from(argv.get(i).expect("missing --output value"));
                }
                "--smoke" => {
                    cfg.k_values = vec![12];
                    cfg.samples = 1;
                    cfg.threads = 8;
                }
                "--help" | "-h" => print_help_and_exit(),
                other => panic!("unknown argument: {other}"),
            }
            i += 1;
        }

        assert!(!cfg.k_values.is_empty());
        assert!(cfg.samples >= 1);
        assert!(cfg.threads >= 1);
        assert!(cfg.log_m >= 1);
        assert!(cfg.quasar_log_rows >= 1);
        assert_eq!(cfg.inverse_rate, 2, "this comparison is fixed to rate 1/2");
        assert_eq!(
            cfg.field_bits, 127,
            "this benchmark is fixed to Mersenne127"
        );

        cfg
    }
}

#[derive(Clone, Debug)]
struct BenchResult {
    system: &'static str,
    k: usize,
    m: usize,
    n: usize,
    p: usize,
    log_a: usize,
    log_b: usize,
    log_c: usize,
    samples: usize,
    threads: usize,
    commit_ms: f64,
    app_prepare_ms: f64,
    sumcheck_prove_ms: f64,
    pcs_open_ms: f64,
    prover_total_ms: f64,
    sumcheck_verify_ms: f64,
    pcs_verify_ms: f64,
    verifier_total_ms: f64,
    pcs_proof_bytes: usize,
    sumcheck_bytes: usize,
    eval_claim_bytes: usize,
    proof_bytes_excl_input_commitments: usize,
    proof_bytes_incl_input_commitments: usize,
}

#[derive(Debug)]
struct MatmulInstance {
    shape: MatmulShape,
    a: MultilinearPolynomial<BenchField>,
    b: MultilinearPolynomial<BenchField>,
    c: MultilinearPolynomial<BenchField>,
}

fn build_instance(shape: MatmulShape, seed: [u8; 32]) -> MatmulInstance {
    let evals = build_evals(&shape, seed);
    MatmulInstance {
        shape,
        a: MultilinearPolynomial::new(evals.a),
        b: MultilinearPolynomial::new(evals.b),
        c: MultilinearPolynomial::new(evals.c),
    }
}

fn prepare_application(instance: &MatmulInstance, rng: ChaCha8Rng) -> AppPrepared {
    matmul_common::prepare_application(
        &instance.shape,
        instance.a.evals(),
        instance.b.evals(),
        instance.c.evals(),
        rng,
    )
}

fn application_seed(shape: &MatmulShape, roots: [&[Output<BenchHash>]; 3], domain: u8) -> [u8; 32] {
    let mut statement = b"quasar-shepherding/matmul/v1".to_vec();
    statement.push(domain);
    for size in [shape.m, shape.n, shape.p] {
        statement.extend_from_slice(&(size as u64).to_le_bytes());
    }
    for commitment in roots {
        statement.extend_from_slice(&(commitment.len() as u64).to_le_bytes());
        for digest in commitment {
            statement.extend_from_slice(digest.as_slice());
        }
    }
    <BenchHash as Hash>::digest(statement).into()
}

// -----------------------------------------------------------------------------
// Standard PCS backends: BaseFold, Brakedown, BrakingBase, QAPCS.
// -----------------------------------------------------------------------------

struct QuasarKeys {
    pp: QABaseProverParams<BenchField, BenchHash>,
    vp: QABaseVerifierParams<BenchField, BenchHash>,
}

fn make_quasar_keys(total_log: usize, args: &Args, domain_tag: usize) -> QuasarKeys {
    assert!(total_log >= args.quasar_log_rows);
    let row_log = total_log - args.quasar_log_rows;
    let num_rows = 1usize << args.quasar_log_rows;
    let row_size = 1usize << row_log;

    let delta = qabase_distance_lower_bound(
        row_log,
        args.inverse_rate,
        args.field_bits,
        args.distance_failure_bits,
    );
    let queries = qabase_queries_from_distance(delta, args.security_bits);

    let mut rng = ChaCha8Rng::from_seed(seed32(args.seed, total_log, domain_tag, 71));
    let mut expected = None;
    let param = if args.quasar_profile.is_empty() {
        quasar_setup::<BenchField, BenchHash>(
            row_size,
            1,
            &mut rng,
            Some(num_rows),
            Some(args.inverse_rate),
            Some(queries),
        )
    } else {
        let mut matching = args
            .quasar_profile
            .iter()
            .filter(|entry| entry[0] == total_log);
        let &[_, qa, tail] = matching.next().expect("missing per-domain Quasar profile");
        assert!(matching.next().is_none() && qa > 0 && tail > 0 && args.inverse_rate == 2);
        expected = Some((qa, tail));
        setup_with_basefold_parameters::<BenchField, BenchHash>(
            row_size,
            num_rows,
            args.inverse_rate,
            qa,
            1,
            tail,
            0,
            rand::thread_rng(),
        )
        .expect("explicit Quasar setup failed")
    };
    let (pp, vp) = quasar_trim::<BenchField, BenchHash>(&param, row_size, 1);
    drop(param);
    if let Some((qa, tail)) = expected {
        assert_eq!((pp.num_queries, vp.num_queries), (qa, qa));
        assert_eq!(pp.basefold_prover_param.benchmark_parameters(), (1, tail, 0));
        assert_eq!(vp.basefold_verifier_param.benchmark_parameters(), (1, tail, 0));
        eprintln!("QUASAR_PARAMETERS log_n={total_log} row_log={row_log} qa_queries={qa} basefold_queries={tail}");
    }

    QuasarKeys { pp, vp }
}

fn reshape_for_quasar(
    poly: &MultilinearPolynomial<BenchField>,
    log_rows: usize,
) -> Vec<Vec<BenchField>> {
    let evals = poly.evals();
    let num_rows = 1usize << log_rows;
    assert_eq!(evals.len() % num_rows, 0);
    let row_len = evals.len() / num_rows;
    assert!(row_len.is_power_of_two());
    evals
        .par_chunks(row_len)
        .map(|row| row.to_vec())
        .collect::<Vec<_>>()
}

fn quasar_open_one(
    keys: &QuasarKeys,
    rows: &[Vec<BenchField>],
    comm: &QABaseCommitment<BenchField, BenchHash>,
    full_point: &[BenchField],
    claimed: BenchField,
) -> (Vec<u8>, Duration) {
    let row_log = keys.pp.num_vars;
    let (z_left, z_right) =
        qabase_split_evaluation_point::<BenchField>(full_point, keys.pp.num_rows, row_log);

    let root: &Output<BenchHash> = comm.as_ref();
    let mut transcript = BenchTranscript::new(());
    transcript.common_field_elements(full_point).unwrap();
    transcript.common_field_element(&claimed).unwrap();
    <BenchTranscript as TranscriptWrite<Output<BenchHash>, BenchField>>::write_commitment(
        &mut transcript,
        root,
    )
    .expect("failed to write Quasar root");

    let start = Instant::now();
    let out = prove_qabase_open_dp23_merged::<BenchField, BenchHash>(
        &keys.pp,
        rows,
        comm,
        z_left,
        z_right,
        claimed,
        &mut transcript,
    )
    .expect("Quasar opening prover failed");
    assert!(out.ok_eval_value);
    let elapsed = start.elapsed();
    (transcript.into_proof(), elapsed)
}

fn quasar_verify_one(
    keys: &QuasarKeys,
    comm: &QABaseCommitment<BenchField, BenchHash>,
    full_point: &[BenchField],
    claimed: BenchField,
    proof: &[u8],
) -> Duration {
    let row_log = keys.vp.num_vars;
    let (z_left, z_right) =
        qabase_split_evaluation_point::<BenchField>(full_point, keys.vp.num_rows, row_log);

    let mut transcript = BenchTranscript::from_proof((), proof);
    let start = Instant::now();
    transcript.common_field_elements(full_point).unwrap();
    transcript.common_field_element(&claimed).unwrap();
    let (ok, _) = verify_qabase_open_dp23_merged::<BenchField, BenchHash>(
        &keys.vp,
        comm,
        z_left,
        z_right,
        claimed,
        &mut transcript,
    )
    .expect("Quasar verifier errored");
    assert!(
        ok,
        "Quasar verifier rejected a valid matrix-multiplication opening"
    );
    start.elapsed()
}

fn bench_quasar(instance: &MatmulInstance, args: &Args) -> BenchResult {
    let keys_a = make_quasar_keys(instance.shape.log_a(), args, 1);
    let keys_b = make_quasar_keys(instance.shape.log_b(), args, 2);
    let keys_c = make_quasar_keys(instance.shape.log_c(), args, 3);

    let mut commit_times = Vec::with_capacity(args.samples);
    let mut app_times = Vec::with_capacity(args.samples);
    let mut sumcheck_prove_times = Vec::with_capacity(args.samples);
    let mut open_times = Vec::with_capacity(args.samples);
    let mut sumcheck_verify_times = Vec::with_capacity(args.samples);
    let mut pcs_verify_times = Vec::with_capacity(args.samples);
    let mut prover_total_times = Vec::with_capacity(args.samples);
    let mut verifier_total_times = Vec::with_capacity(args.samples);
    let mut last_pcs_proof_bytes = 0usize;
    let mut last_sumcheck_bytes = 0usize;

    for sample in 0..args.samples {
        let prover_total_start = Instant::now();

        let commit_start = Instant::now();
        // Start from the same original evaluation tables as the standard PCS
        // backends.  Include allocation, copying, and layout preparation in
        // every sample rather than reusing a precomputed row matrix.
        let rows_a = reshape_for_quasar(&instance.a, args.quasar_log_rows);
        let rows_b = reshape_for_quasar(&instance.b, args.quasar_log_rows);
        let rows_c = reshape_for_quasar(&instance.c, args.quasar_log_rows);
        let mut ct_a = BenchTranscript::new(());
        let comm_a =
            quasar_commit_and_write::<BenchField, BenchHash>(&keys_a.pp, &rows_a, &mut ct_a);
        let mut ct_b = BenchTranscript::new(());
        let comm_b =
            quasar_commit_and_write::<BenchField, BenchHash>(&keys_b.pp, &rows_b, &mut ct_b);
        let mut ct_c = BenchTranscript::new(());
        let comm_c =
            quasar_commit_and_write::<BenchField, BenchHash>(&keys_c.pp, &rows_c, &mut ct_c);
        let commit_elapsed = commit_start.elapsed();
        commit_times.push(commit_elapsed);
        drop((ct_a, ct_b, ct_c));

        let roots = [comm_a.as_ref(), comm_b.as_ref(), comm_c.as_ref()];
        let coin_seed = application_seed(&instance.shape, roots, 1);
        let app_start = Instant::now();
        let app = prepare_application(instance, ChaCha8Rng::from_seed(coin_seed));
        let app_elapsed = app_start.elapsed();
        app_times.push(app_elapsed);

        let sc_seed = application_seed(&instance.shape, roots, 2);
        let sc_start = Instant::now();
        let sc = prove_product_sumcheck(
            &app.a_y,
            &app.b_y,
            app.c_eval,
            ChaCha8Rng::from_seed(sc_seed),
        );
        let sc_elapsed = sc_start.elapsed();
        sumcheck_prove_times.push(sc_elapsed);

        let (point_a, point_b, point_c) = application_points(&app, &sc.ry);

        let (proof_a, open_a) = quasar_open_one(&keys_a, &rows_a, &comm_a, &point_a, sc.a_eval);
        let (proof_b, open_b) = quasar_open_one(&keys_b, &rows_b, &comm_b, &point_b, sc.b_eval);
        let (proof_c, open_c) = quasar_open_one(&keys_c, &rows_c, &comm_c, &point_c, app.c_eval);
        let open_elapsed = open_a + open_b + open_c;
        open_times.push(open_elapsed);

        let prover_total = prover_total_start.elapsed();
        prover_total_times.push(prover_total);

        // Each Quasar opening transcript begins with the corresponding input
        // commitment root because the custom verifier reads it from the
        // transcript.  Strip those three 32-byte roots here so the common
        // accounting below treats input commitments uniformly across all PCSs.
        // `proof_bytes_incl_input_commitments` adds the three roots back once.
        let raw_quasar_opening_bytes = proof_a.len() + proof_b.len() + proof_c.len();
        assert!(raw_quasar_opening_bytes >= 3 * HASH_BYTES);
        last_pcs_proof_bytes = raw_quasar_opening_bytes - 3 * HASH_BYTES;
        last_sumcheck_bytes = product_sumcheck_bytes(sc.proof.rounds.len());

        let verifier_total_start = Instant::now();

        let sc_verify_start = Instant::now();
        let verifier_ry = verify_product_sumcheck(
            &sc.proof,
            app.c_eval,
            sc.a_eval,
            sc.b_eval,
            ChaCha8Rng::from_seed(sc_seed),
        )
        .expect("sumcheck verifier rejected");
        assert_eq!(verifier_ry, sc.ry);
        let sc_verify_elapsed = sc_verify_start.elapsed();
        sumcheck_verify_times.push(sc_verify_elapsed);

        let v_a = quasar_verify_one(&keys_a, &comm_a, &point_a, sc.a_eval, &proof_a);
        let v_b = quasar_verify_one(&keys_b, &comm_b, &point_b, sc.b_eval, &proof_b);
        let v_c = quasar_verify_one(&keys_c, &comm_c, &point_c, app.c_eval, &proof_c);
        let pcs_verify_elapsed = v_a + v_b + v_c;
        pcs_verify_times.push(pcs_verify_elapsed);

        let verifier_total = verifier_total_start.elapsed();
        verifier_total_times.push(verifier_total);

        black_box((&comm_a, &comm_b, &comm_c));

        eprintln!(
            "[Quasar] k={} sample={} dims={}x{} * {}x{}: commit={:.3} app={:.3} sc={:.3} open={:.3} prover={:.3} verify={:.3} proof={} B",
            instance.shape.k,
            sample,
            instance.shape.m,
            instance.shape.n,
            instance.shape.n,
            instance.shape.p,
            ms(commit_elapsed),
            ms(app_elapsed),
            ms(sc_elapsed),
            ms(open_elapsed),
            ms(prover_total),
            ms(verifier_total),
            last_pcs_proof_bytes + last_sumcheck_bytes + 3 * field_bytes(),
        );
    }

    build_result(
        "Quasar",
        instance,
        args,
        &commit_times,
        &app_times,
        &sumcheck_prove_times,
        &open_times,
        &prover_total_times,
        &sumcheck_verify_times,
        &pcs_verify_times,
        &verifier_total_times,
        last_pcs_proof_bytes,
        last_sumcheck_bytes,
    )
}

// -----------------------------------------------------------------------------
// Main driver.
// -----------------------------------------------------------------------------

fn main() {
    let args = Args::parse();

    if let Some(parent) = args.output.parent() {
        create_dir_all(parent).expect("failed to create output directory");
    }
    write_header_if_new(&args.output);

    env::set_var("RAYON_NUM_THREADS", args.threads.to_string());
    let pool = ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build()
        .expect("failed to construct Rayon thread pool");

    eprintln!("matrix-multiplication benchmark config: {args:?}");
    eprintln!("CSV: {}", args.output.display());
    eprintln!(
        "Commit timing includes input copies, PCS layout preparation, encoding, and Merkle construction; witness generation and setup/trim are excluded."
    );
    if args.samples >= 5 {
        eprintln!(
            "Each parameter point executes {} times: 2 warmups, then {} timed executions averaged.",
            args.samples,
            args.samples - 2,
        );
    }

    pool.install(|| {
        eprintln!("rayon current_num_threads = {}", current_num_threads());

        for &k in &args.k_values {
            let shape = if args.square_inner {
                MatmulShape::square_inner(k, args.log_m)
            } else {
                MatmulShape::from_k(k, args.log_m)
            };
            eprintln!(
                "\n=== k={k}: A={}x{} (2^{}), B={}x{} (2^{}), C={}x{} (2^{}) ===",
                shape.m,
                shape.n,
                shape.log_a(),
                shape.n,
                shape.p,
                shape.log_b(),
                shape.m,
                shape.p,
                shape.log_c(),
            );

            let instance_seed = seed32(args.seed, k, usize::MAX - 1, 31);
            let instance = build_instance(shape, instance_seed);

            let result = bench_quasar(&instance, &args);
            print_result(&result);
            append_result(&args.output, &result);

            drop(instance);
        }
    });
}

// -----------------------------------------------------------------------------
// Utilities / CSV.
// -----------------------------------------------------------------------------

fn build_result(
    name: &'static str,
    instance: &MatmulInstance,
    args: &Args,
    commit_times: &[Duration],
    app_times: &[Duration],
    sumcheck_prove_times: &[Duration],
    open_times: &[Duration],
    prover_total_times: &[Duration],
    sumcheck_verify_times: &[Duration],
    pcs_verify_times: &[Duration],
    verifier_total_times: &[Duration],
    pcs_proof_bytes: usize,
    sumcheck_bytes: usize,
) -> BenchResult {
    let commit_ms = ms(avg_after_warmup(commit_times));
    let app_prepare_ms = ms(avg_after_warmup(app_times));
    let sumcheck_prove_ms = ms(avg_after_warmup(sumcheck_prove_times));
    let pcs_open_ms = ms(avg_after_warmup(open_times));
    let prover_total_ms = ms(avg_after_warmup(prover_total_times));
    let sumcheck_verify_ms = ms(avg_after_warmup(sumcheck_verify_times));
    let pcs_verify_ms = ms(avg_after_warmup(pcs_verify_times));
    let verifier_total_ms = ms(avg_after_warmup(verifier_total_times));

    // The three final field evaluations A(r_x,r_y), B(r_y,r_z), C(r_x,r_z)
    // are application messages and must be counted once in addition to the PCS
    // transcript bytes.  Input commitments are reported separately as 3x32 B.
    let eval_claim_bytes = 3 * field_bytes();
    let proof_excl = pcs_proof_bytes + sumcheck_bytes + eval_claim_bytes;
    let proof_incl = proof_excl + 3 * HASH_BYTES;

    BenchResult {
        system: name,
        k: instance.shape.k,
        m: instance.shape.m,
        n: instance.shape.n,
        p: instance.shape.p,
        log_a: instance.shape.log_a(),
        log_b: instance.shape.log_b(),
        log_c: instance.shape.log_c(),
        samples: args.samples,
        threads: current_num_threads(),
        commit_ms,
        app_prepare_ms,
        sumcheck_prove_ms,
        pcs_open_ms,
        prover_total_ms,
        sumcheck_verify_ms,
        pcs_verify_ms,
        verifier_total_ms,
        pcs_proof_bytes,
        sumcheck_bytes,
        eval_claim_bytes,
        proof_bytes_excl_input_commitments: proof_excl,
        proof_bytes_incl_input_commitments: proof_incl,
    }
}

fn field_bytes() -> usize {
    BenchField::ZERO.to_repr().as_ref().len()
}

fn product_sumcheck_bytes(rounds: usize) -> usize {
    3 * rounds * field_bytes()
}

fn avg_after_warmup(times: &[Duration]) -> Duration {
    assert!(!times.is_empty());
    let start = if times.len() >= 5 { 2 } else { 0 };
    let sum = times[start..]
        .iter()
        .copied()
        .fold(Duration::ZERO, |acc, t| acc + t);
    sum / ((times.len() - start) as u32)
}

fn ms(t: Duration) -> f64 {
    t.as_secs_f64() * 1_000.0
}

fn write_header_if_new(path: &Path) {
    if !path.exists() {
        let mut file = File::create(path).expect("failed to create CSV");
        writeln!(
            file,
            "system,k,m,n,p,log_a,log_b,log_c,samples,threads,commit_ms,app_prepare_ms,sumcheck_prove_ms,pcs_open_ms,prover_total_ms,sumcheck_verify_ms,pcs_verify_ms,verifier_total_ms,pcs_proof_bytes,sumcheck_bytes,eval_claim_bytes,proof_bytes_excl_input_commitments,proof_bytes_incl_input_commitments,proof_kb_excl_input_commitments,proof_kb_incl_input_commitments"
        )
        .unwrap();
    }
}

fn append_result(path: &Path, r: &BenchResult) {
    let mut file = OpenOptions::new()
        .append(true)
        .open(path)
        .expect("failed to open CSV");
    writeln!(
        file,
        "{},{},{},{},{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{},{},{:.3},{:.3}",
        r.system,
        r.k,
        r.m,
        r.n,
        r.p,
        r.log_a,
        r.log_b,
        r.log_c,
        r.samples,
        r.threads,
        r.commit_ms,
        r.app_prepare_ms,
        r.sumcheck_prove_ms,
        r.pcs_open_ms,
        r.prover_total_ms,
        r.sumcheck_verify_ms,
        r.pcs_verify_ms,
        r.verifier_total_ms,
        r.pcs_proof_bytes,
        r.sumcheck_bytes,
        r.eval_claim_bytes,
        r.proof_bytes_excl_input_commitments,
        r.proof_bytes_incl_input_commitments,
        r.proof_bytes_excl_input_commitments as f64 / 1024.0,
        r.proof_bytes_incl_input_commitments as f64 / 1024.0,
    )
    .unwrap();
}

fn print_result(r: &BenchResult) {
    println!(
        "{} k={} [{}x{} * {}x{}] prover={:.3} ms (commit {:.3}, app {:.3}, sc {:.3}, open {:.3}) verifier={:.3} ms proof={:.2} KB",
        r.system,
        r.k,
        r.m,
        r.n,
        r.n,
        r.p,
        r.prover_total_ms,
        r.commit_ms,
        r.app_prepare_ms,
        r.sumcheck_prove_ms,
        r.pcs_open_ms,
        r.verifier_total_ms,
        r.proof_bytes_excl_input_commitments as f64 / 1024.0,
    );
}

fn print_help_and_exit() -> ! {
    eprintln!(
        "Verifiable matrix-multiplication benchmark\n\n\
         CPU sweep:\n\
           cargo bench -p benchmark --bench matmul_bench -- \\\n             --k 20..=30 \\\n\\\n             --samples 5 --threads 32 \\\n             --quasar-log-rows 8 \\\n             --inverse-rate 2 --field-bits 127 \\\n             --security 100 --distance-failure 100\n\n\
         Options:\n\
           --k LIST                  exponents, e.g. 20..=30 or 24,26,28\n\
           --samples N               measured repetitions (default 5)\n\
           --threads N               Rayon workers (default 32)\n\
           --log-m K                 m=2^K (default 5 => 32)\n\
           --square-inner            use n=p=2^(k/2), requires even k\n\
           --quasar-profile LIST     comma-separated LOG_N:QA_QUERIES:BASEFOLD_QUERIES\n\
           --quasar-log-rows K       internal Quasar rows=2^K (default 8)\n\
           --output PATH             CSV output path\n\
           --smoke                   k=12, one sample, 8 threads\n\n\
         Quasar-GPU is intentionally not emulated in this CPU target. Run the\n\
         qa_gpu_overlay matmul_bench_gpu binary for the device-resident path."
    );
    std::process::exit(0)
}
