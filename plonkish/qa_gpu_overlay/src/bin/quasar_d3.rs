//! CPU and CUDA benchmarks for the D3 transcript. Setup and witness creation are excluded.
#[cfg(feature = "cuda")]
use plonkish_backend::pcs::multilinear::quasar_gpu::ProverBackend;
use plonkish_backend::{
    pcs::multilinear::quasar::{self, d3},
    util::{
        arithmetic::Field,
        hash::{Blake2s, Output},
        new_fields::Mersenne127 as F,
        transcript::{FieldTranscript, InMemoryTranscript, Keccak256Transcript, Transcript},
    },
    Error,
};
#[cfg(feature = "cuda")]
use qa_gpu_overlay::quasar_prover::QuasarGpuProver;
use rand_chacha::{
    rand_core::{OsRng, RngCore, SeedableRng},
    ChaCha20Rng, ChaCha8Rng,
};
use std::{
    env,
    fs::File,
    io::{Cursor, Write},
    path::Path,
    time::Instant,
};

type Tr = Keccak256Transcript<Cursor<Vec<u8>>>;

fn bind(
    tr: &mut Tr,
    metadata: &[F],
    roots: &[Output<Blake2s>],
    point: &[F],
    value: F,
) -> Result<(), Error> {
    tr.start_quasar_d3();
    tr.common_field_elements(metadata)?;
    <Tr as Transcript<Output<Blake2s>, F>>::common_commitments(tr, roots)?;
    tr.common_field_elements(point)?;
    tr.common_field_element(&value)
}

fn protocol<T>(result: Result<T, Error>) -> Result<T, String> {
    result.map_err(|error| format!("{error:?}"))
}

#[cfg(feature = "cuda")]
fn sumcheck_rounds(gpu: &QuasarGpuProver) -> u64 {
    gpu.backend
        .stats()
        .get("sumcheck_round")
        .map_or(0, |stat| stat.calls)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    let (batch_rows, arguments) = match arguments.as_slice() {
        [option, batch, rest @ ..] if option == "--gpu" => (Some(batch.parse::<usize>()?), rest),
        args => (None, args),
    };
    #[cfg(not(feature = "cuda"))]
    if batch_rows.is_some() {
        return Err("--gpu requires a CUDA build".into());
    }
    let [log_n, log_rows, t, q, workers, samples, seed, output] = arguments else {
        return Err(
            "usage: quasar_d3 [--gpu BATCH_ROWS] LOG_N LOG_ROWS T Q THREADS SAMPLES 64_HEX_SEED|random CSV".into(),
        );
    };
    let log_n: usize = log_n.parse()?;
    let log_rows: usize = log_rows.parse()?;
    let t: usize = t.parse()?;
    let q: usize = q.parse()?;
    let workers: usize = workers.parse()?;
    let samples: usize = samples.parse()?;
    if log_n >= usize::BITS as usize - 1
        || log_n <= log_rows
        || log_rows == 0
        || q == 0
        || workers == 0
        || samples == 0
        || batch_rows == Some(0)
    {
        return Err("invalid D3 dimensions or run count".into());
    }
    let n2 = log_n - log_rows;
    let rows = 1 << log_rows;
    let columns = 2 << n2;
    if !(1..=columns).contains(&t) {
        return Err("D3 QA query count must be between one and the column count".into());
    }
    let mut setup_seed = [0; 32];
    if seed == "random" {
        OsRng.try_fill_bytes(&mut setup_seed)?;
    } else {
        if seed.len() != 64 || !seed.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err("invalid D3 setup seed".into());
        }
        for (i, byte) in setup_seed.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&seed[2 * i..2 * i + 2], 16)?;
        }
    }
    let seed_hex = setup_seed
        .iter()
        .map(|v| format!("{v:02x}"))
        .collect::<String>();
    println!("D3 setup_seed={seed_hex}");
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build_global()?;

    let setup_start = Instant::now();
    let setup = protocol(quasar::setup_with_basefold_parameters::<F, Blake2s>(
        1 << n2,
        rows,
        2,
        t,
        1,
        q,
        0,
        ChaCha20Rng::from_seed(setup_seed),
    ))?;
    let (pp, vp) = quasar::trim::<F, Blake2s>(&setup, 1 << n2, 1);
    drop(setup);
    let index = d3::build_index(&pp);
    let diagonal_roots = index.roots();
    let mut roots = diagonal_roots.clone();
    roots.extend(
        pp.e_commitments
            .iter()
            .flat_map(|c| AsRef::<[Output<Blake2s>]>::as_ref(c).iter().cloned()),
    );
    let mut setup_time = setup_start.elapsed();
    let metadata = [log_n, log_rows, 2, 1, n2, t, q].map(|v| F::from(v as u64));

    let mut rng = ChaCha8Rng::seed_from_u64(0x515541534152);
    let word = (0..rows)
        .map(|_| {
            (0..1 << n2)
                .map(|_| F::random(&mut rng))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let left = (0..log_rows)
        .map(|_| F::random(&mut rng))
        .collect::<Vec<_>>();
    let right = (0..n2).map(|_| F::random(&mut rng)).collect::<Vec<_>>();
    let point = [right.as_slice(), left.as_slice()].concat();
    let value = quasar::eval_mle_from_evals(&word.concat(), &point);

    let device_setup = Instant::now();
    #[cfg(feature = "cuda")]
    let mut gpu = batch_rows
        .map(|batch| QuasarGpuProver::new(&pp, &word, batch))
        .transpose()?;
    setup_time += device_setup.elapsed();
    let setup_ms = setup_time.as_secs_f64() * 1e3;
    let backend = if batch_rows.is_some() { "gpu" } else { "cpu" };
    let storage = match (batch_rows, env::var_os("QUASAR_MANAGED_CODEWORD")) {
        (None, _) => "host",
        (Some(_), None) => "resident",
        (Some(_), Some(_)) => "host-backed managed",
    };
    println!("D3 {backend}, storage={storage}, setup_ms={setup_ms:.6}, QA queries={t}, RFC queries={q}, claims={}, folds={n2}", d3::CLAIMS);

    let mut csv = File::create(Path::new(output))?;
    writeln!(csv, "profile,log_n,log_rows,threads,qa_queries,rfc_queries,folds,J,sample,warmup,verified,setup_ms,commit_ms,open_ms,prover_ms,verify_ms,opening_bytes,setup_seed,backend,storage,gpu_batch_rows,gpu_sumcheck_rounds")?;
    for sample in 0..=samples {
        let mut tr = Tr::new(());
        protocol(bind(&mut tr, &metadata, &roots, &point, value))?;
        let cpu = |tr: &mut Tr| -> Result<_, String> {
            let start = Instant::now();
            let commitment = quasar::commit_and_write(&pp, &word, tr);
            let commit = start.elapsed();
            let start = Instant::now();
            protocol(d3::prove(
                &pp,
                &index,
                &word,
                &commitment,
                &left,
                &right,
                value,
                tr,
            ))?;
            let root = AsRef::<Output<Blake2s>>::as_ref(&commitment).clone();
            Ok((root, commit, start.elapsed(), 0))
        };
        #[cfg(not(feature = "cuda"))]
        let (root, commit, open, rounds) = cpu(&mut tr)?;
        #[cfg(feature = "cuda")]
        let (root, commit, open, rounds) = if let Some(gpu) = &mut gpu {
            let start = Instant::now();
            let commitment = protocol(gpu.commit(&pp, &mut tr))?;
            let commit = start.elapsed();
            let initial_rounds = sumcheck_rounds(gpu);
            let start = Instant::now();
            protocol(gpu.open_d3(&pp, &index, &commitment, &left, &right, value, &mut tr))?;
            let open = start.elapsed();
            let rounds = sumcheck_rounds(gpu) - initial_rounds;
            if rounds != (7 * n2 + 2) as u64 {
                return Err(format!("D3 CUDA opening executed {rounds} shared-branch and batch sumcheck rounds, expected {}", 7*n2+2).into());
            }
            let root = AsRef::<Output<Blake2s>>::as_ref(&commitment).clone();
            gpu.committer.reclaim(commitment)?;
            (root, commit, open, rounds)
        } else {
            cpu(&mut tr)?
        };
        let proof = tr.into_proof();

        let start = Instant::now();
        let mut tr = Tr::from_proof((), &proof);
        protocol(bind(&mut tr, &metadata, &roots, &point, value))?;
        protocol(d3::verify(
            &vp,
            &diagonal_roots,
            &root,
            &left,
            &right,
            value,
            &mut tr,
        ))?;
        protocol(tr.require_end())?;
        let verify = start.elapsed();
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
        let opening_bytes = proof.len() - 32;
        let label = if sample == 0 {
            "warmup".to_string()
        } else {
            (sample - 1).to_string()
        };
        writeln!(csv, "D3,{log_n},{log_rows},{workers},{t},{q},{n2},{},{label},{},true,{setup_ms:.6},{:.6},{:.6},{:.6},{:.6},{opening_bytes},{seed_hex},{backend},{storage},{},{rounds}",
            d3::CLAIMS, sample == 0, ms(commit), ms(open), ms(commit+open), ms(verify), batch_rows.unwrap_or(0))?;
        csv.flush()?;
        println!("D3 {label} verified, commit_ms={:.3}, open_ms={:.3}, verify_ms={:.3}, opening_bytes={opening_bytes}", ms(commit), ms(open), ms(verify));
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error:?}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d3_rejects_changed_statement_roots_and_authentication() {
        let params = quasar::setup_with_basefold_parameters::<F, Blake2s>(
            16,
            4,
            2,
            11,
            1,
            9,
            0,
            ChaCha20Rng::from_seed([21; 32]),
        )
        .unwrap();
        let (pp, vp) = quasar::trim::<F, Blake2s>(&params, 16, 1);
        let index = d3::build_index(&pp);
        let roots = index.roots();
        let word = (0..4)
            .map(|row| {
                (0..16)
                    .map(|col| F::from((row * 16 + col + 1) as u64))
                    .collect()
            })
            .collect::<Vec<Vec<_>>>();
        let left = [F::from(3), F::from(10)];
        let right = [F::from(15), F::from(2), F::from(8), F::from(125)];
        let point = [right.as_slice(), left.as_slice()].concat();
        let value = quasar::eval_mle_from_evals(&word.concat(), &point);
        let metadata = [
            F::from(6),
            F::from(2),
            F::from(2),
            F::ONE,
            F::from(4),
            F::from(11),
            F::from(9),
        ];
        let mut tr = Tr::new(());
        bind(&mut tr, &metadata, &roots, &point, value).unwrap();
        let commitment = quasar::commit_and_write(&pp, &word, &mut tr);
        d3::prove(
            &pp,
            &index,
            &word,
            &commitment,
            &left,
            &right,
            value,
            &mut tr,
        )
        .unwrap();
        let proof = tr.into_proof();
        #[cfg(feature = "cuda")]
        {
            let mut gpu = QuasarGpuProver::new(&pp, &word, 4).unwrap();
            let mut tr = Tr::new(());
            bind(&mut tr, &metadata, &roots, &point, value).unwrap();
            let commitment = gpu.commit(&pp, &mut tr).unwrap();
            gpu.open_d3(&pp, &index, &commitment, &left, &right, value, &mut tr)
                .unwrap();
            assert_eq!(sumcheck_rounds(&gpu), 7 * right.len() as u64 + 2);
            assert_eq!(tr.into_proof(), proof);
        }
        let verify = |bytes: &[u8], y: F| {
            let mut tr = Tr::from_proof((), bytes);
            bind(&mut tr, &metadata, &roots, &point, y).unwrap();
            d3::verify(&vp, &roots, commitment.as_ref(), &left, &right, y, &mut tr)?;
            tr.require_end()
        };
        assert!(verify(&proof, value).is_ok());
        assert!(verify(&proof, value + F::ONE).is_err());
        for offset in [0, 32, 192, proof.len() / 2, proof.len() - 1] {
            let mut malformed = proof.clone();
            malformed[offset] ^= 1;
            assert!(verify(&malformed, value).is_err(), "changed byte {offset}");
        }
        assert!(verify(&proof[..32], value).is_err());
        let mut trailing = proof;
        trailing.push(0);
        assert!(verify(&trailing, value).is_err());
    }
}
