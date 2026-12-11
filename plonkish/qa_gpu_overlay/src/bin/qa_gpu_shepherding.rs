#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use plonkish_backend::{
        pcs::multilinear::quasar::QAParams,
        util::{arithmetic::Field, new_fields::Mersenne127 as F},
    };
    use qa_gpu_overlay::{cpu::qa_encode_cpu_serial_single_row, gpu::GpuQaEncoder};
    use rand_chacha::{rand_core::SeedableRng, ChaCha8Rng};
    use std::{
        io::{self, Write},
        time::Instant,
    };

    let mut args = std::env::args().skip(1);
    let k: u32 = args.next().ok_or("expected log message length")?.parse()?;
    let measure_memory = match args.next().as_deref() {
        None => false,
        Some("--device-memory") => true,
        Some(_) => return Err("expected --device-memory".into()),
    };
    assert!((1..usize::BITS).contains(&k));
    let mut rng = ChaCha8Rng::seed_from_u64(0x5155_4153_4152);
    let message: Vec<F> = (0..1usize << k).map(|_| F::random(&mut rng)).collect();
    let qa = QAParams::<F>::new_random(message.len(), 2, &mut rng);
    let reference = (!measure_memory).then(|| qa_encode_cpu_serial_single_row(&message, &qa));
    let start = Instant::now();
    let mut gpu = GpuQaEncoder::new(&qa, 1)?;
    let input = gpu.register_input(message)?;
    let mut output = gpu.allocate_output(1)?;
    let setup_ms = start.elapsed().as_secs_f64() * 1000.0;
    if measure_memory {
        gpu.encode_rows_into(&input, &mut output)?;
        // The allocation path retains the device coefficient, staging, WHT
        // and output buffers until the encoder is dropped.
        let usage = std::process::Command::new("nvidia-smi")
            .args([
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ])
            .output()?;
        if !usage.status.success() {
            return Err(String::from_utf8_lossy(&usage.stderr).into_owned().into());
        }
        let pid = std::process::id();
        let bytes = String::from_utf8(usage.stdout)?
            .lines()
            .find_map(|line| {
                let (process, mib) = line.split_once(',')?;
                (process.trim().parse::<u32>().ok()? == pid)
                    .then(|| mib.trim().parse::<u64>().ok().map(|mib| mib << 20))
                    .flatten()
            })
            .ok_or("GPU memory for this process is unavailable")?;
        println!("{k},{bytes}");
        return Ok(());
    }
    let reference = reference.unwrap();
    let mut csv = io::stdout().lock();
    writeln!(csv, "sample,total_ms,setup_ms,h2d_ms,d2h_ms,device_input_copy_ms,first_wht_ms,product_ms,second_wht_ms,assemble_ms,kernel_ms,cuda_ms")?;
    for iteration in 0..4 {
        let timing = gpu.encode_rows_into(&input, &mut output)?;
        assert_eq!(output.as_slice(), reference.as_slice());
        if iteration != 0 {
            let kernel_ms =
                timing.first_wht_ms + timing.scaling_ms + timing.second_wht_ms + timing.assemble_ms;
            writeln!(
                csv,
                "{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                iteration - 1,
                timing.total_wall.as_secs_f64() * 1000.0,
                setup_ms,
                timing.host_to_device_ms,
                timing.device_to_host_ms,
                timing.device_input_copy_ms,
                timing.first_wht_ms,
                timing.scaling_ms,
                timing.second_wht_ms,
                timing.assemble_ms,
                kernel_ms,
                timing.total_cuda_ms
            )?;
            csv.flush()?;
        }
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("Build with --features cuda");
    std::process::exit(1);
}
