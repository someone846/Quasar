//! CPU-only reproduction of Figure 1's single-codeword QA encoder.
//! Timed end-to-end samples call the original functions without instrumentation.
use plonkish_backend::{
    pcs::multilinear::quasar::QAParams,
    util::{arithmetic::Field, new_fields::Mersenne127 as F},
};
use qa_gpu_overlay::cpu::{qa_encode_cpu_parallel_single_row, qa_encode_cpu_serial_single_row};
use rand_chacha::{rand_core::SeedableRng, ChaCha8Rng};
use rayon::{prelude::*, ThreadPool, ThreadPoolBuilder};
use std::{env, fs::File, hint::black_box, io::Write, time::Instant};

fn milliseconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

// Same stage ordering and task partitioning as wht_parallel_single_row;
// profiling is a separate experiment and never supplies end-to-end samples.
fn profiled_wht(values: &mut [F]) -> Vec<(usize, &'static str, usize, f64)> {
    let workers = rayon::current_num_threads();
    let mut timings = Vec::new();
    let mut half = 1;
    while half < values.len() {
        let start = Instant::now();
        let block_len = 2 * half;
        let blocks = values.len() / block_len;
        let butterfly = |(a, b): (&mut F, &mut F)| {
            let x = *a;
            let y = *b;
            *a = x + y;
            *b = x - y;
        };
        let (mode, barriers) = if blocks >= 4 * workers {
            values.par_chunks_mut(block_len).for_each(|block| {
                let (left, right) = block.split_at_mut(half);
                left.iter_mut().zip(right.iter_mut()).for_each(butterfly);
            });
            ("parallel-blocks", 1)
        } else if half >= 1024 {
            values.chunks_mut(block_len).for_each(|block| {
                let (left, right) = block.split_at_mut(half);
                left.par_iter_mut()
                    .zip(right.par_iter_mut())
                    .for_each(butterfly);
            });
            ("serial-blocks-parallel-elements", blocks)
        } else {
            values.chunks_mut(block_len).for_each(|block| {
                let (left, right) = block.split_at_mut(half);
                left.iter_mut().zip(right.iter_mut()).for_each(butterfly);
            });
            ("serial", 0)
        };
        timings.push((
            half.ilog2() as usize + 1,
            mode,
            barriers,
            milliseconds(start),
        ));
        half *= 2;
    }
    timings
}

fn profile(
    message: &[F],
    params: &QAParams<F>,
    workers: usize,
    sample: usize,
    stages: &mut File,
    layers: &mut File,
) -> Vec<F> {
    assert_eq!(params.inverse_rate, 2);
    let total = Instant::now();
    let start = Instant::now();
    let mut transformed = message.to_vec();
    let input_copy = milliseconds(start);
    let start = Instant::now();
    let first_layers = profiled_wht(&mut transformed);
    let first_wht = milliseconds(start);
    let start = Instant::now();
    let mut codeword = vec![F::ZERO; 2 * message.len()];
    let allocation = milliseconds(start);
    let mut product = 0.0;
    let mut second_wht = 0.0;
    let mut second_layers = Vec::new();
    // Preserve the original outer Rayon context for the parity block.
    codeword[message.len()..]
        .par_chunks_mut(message.len())
        .zip(params.e.par_iter())
        .map(|(block, coefficients)| {
            let start = Instant::now();
            block
                .par_iter_mut()
                .zip(transformed.par_iter())
                .zip(coefficients.par_iter())
                .for_each(|((out, value), coefficient)| *out = *value * *coefficient);
            let mul = milliseconds(start);
            let start = Instant::now();
            let timing = profiled_wht(block);
            (mul, milliseconds(start), timing)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .for_each(|(mul, wht, timing)| {
            product = mul;
            second_wht = wht;
            second_layers = timing;
        });
    let start = Instant::now();
    codeword[..message.len()].copy_from_slice(message);
    let systematic_copy = milliseconds(start);
    let start = Instant::now();
    drop(transformed);
    let free_middle = milliseconds(start);
    let total = milliseconds(total);
    writeln!(stages, "{workers},{sample},{input_copy:.6},{first_wht:.6},{allocation:.6},{product:.6},{second_wht:.6},{systematic_copy:.6},{free_middle:.6},{total:.6}").unwrap();
    for (transform, timing) in [(1, first_layers), (2, second_layers)] {
        for (layer, mode, barriers, ms) in timing {
            writeln!(
                layers,
                "{workers},{sample},{transform},{layer},{mode},{barriers},{ms:.6}"
            )
            .unwrap();
        }
    }
    codeword
}

fn measure(
    pool: &ThreadPool,
    serial: bool,
    message: &[F],
    params: &QAParams<F>,
    warmups: usize,
    repetitions: usize,
    samples: &mut File,
) {
    let mode = if serial { "serial" } else { "parallel" };
    let workers = pool.current_num_threads();
    pool.install(|| {
        for sample in 0..warmups + repetitions {
            let start = Instant::now();
            let output = if serial {
                qa_encode_cpu_serial_single_row(message, params)
            } else {
                qa_encode_cpu_parallel_single_row(message, params)
            };
            black_box(output.as_slice());
            // Match encoding_comparison::timed_samples: include output destruction.
            drop(output);
            let elapsed = milliseconds(start);
            if sample >= warmups {
                let sample = sample - warmups;
                writeln!(samples, "{mode},{workers},{sample},{elapsed:.6}").unwrap();
                samples.flush().unwrap();
                println!("mode={mode} threads={workers} sample={sample} ms={elapsed:.3}");
            }
        }
    });
}

fn main() {
    let mut log_n = 25;
    let mut warmups = 5;
    let mut repetitions = 10;
    let mut profiles = 3;
    let mut workers = vec![1, 8, 32];
    let mut prefix = String::from("qa_cpu_scaling");
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let value = args.next().expect("each option requires a value");
        match arg.as_str() {
            "--log-n" => log_n = value.parse().unwrap(),
            "--warmups" => warmups = value.parse().unwrap(),
            "--repetitions" => repetitions = value.parse().unwrap(),
            "--profiles" => profiles = value.parse().unwrap(),
            "--threads" => workers = value.split(',').map(|x| x.parse().unwrap()).collect(),
            "--output-prefix" => prefix = value,
            _ => panic!("unknown option {arg}"),
        }
    }
    assert!(log_n < usize::BITS && repetitions > 0 && workers.iter().all(|&n| n > 0));
    let mut samples = File::create(format!("{prefix}_samples.csv")).unwrap();
    let mut stages = File::create(format!("{prefix}_stages.csv")).unwrap();
    let mut layers = File::create(format!("{prefix}_layers.csv")).unwrap();
    writeln!(samples, "mode,threads,sample,total_ms").unwrap();
    writeln!(stages, "threads,sample,input_copy_ms,first_wht_ms,output_alloc_ms,product_ms,second_wht_ms,systematic_copy_ms,free_middle_ms,total_ms").unwrap();
    writeln!(
        layers,
        "threads,sample,transform,layer,mode,parallel_invocations,ms"
    )
    .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(0x5155_4153_4152);
    let message: Vec<F> = (0..1usize << log_n).map(|_| F::random(&mut rng)).collect();
    let params = QAParams::<F>::new_random(message.len(), 2, &mut rng);
    println!("N=2^{log_n}, field_bytes={}, inverse_rate=2 warmups={warmups} repetitions={repetitions} profiles={profiles} threads={workers:?}", std::mem::size_of::<F>());
    let serial_pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    measure(
        &serial_pool,
        true,
        &message,
        &params,
        warmups,
        repetitions,
        &mut samples,
    );
    let reference = serial_pool.install(|| qa_encode_cpu_serial_single_row(&message, &params));
    for n in workers {
        let pool = ThreadPoolBuilder::new().num_threads(n).build().unwrap();
        measure(
            &pool,
            false,
            &message,
            &params,
            warmups,
            repetitions,
            &mut samples,
        );
        pool.install(|| {
            assert_eq!(
                qa_encode_cpu_parallel_single_row(&message, &params),
                reference
            );
            for sample in 0..profiles {
                let output = profile(&message, &params, n, sample, &mut stages, &mut layers);
                assert_eq!(output, reference, "profile differs from original encoder");
            }
        });
        println!("threads={n}: exact serial/parallel/profile equality passed");
    }
}
