//! Rate-half CPU profile for the shepherd D3 evaluation protocol.
use super::*;
use crate::{
    pcs::multilinear::{
        basefold::{self, d3 as folding},

    },
    piop::sum_check::eq_xy_eval,
    poly::Polynomial,
    util::transcript::UniformIndexTranscript,
};
use std::collections::HashSet;

type Sc<F> = ClassicSumCheck<EvaluationsProver<F>>;
type Claim<F> = (usize, Vec<F>, F);
pub const CLAIMS: usize = 10;

pub struct IndexProver<H: Hash> {
    diagonals: Vec<folding::MerkleTree<H>>,
}

impl<H: Hash> IndexProver<H> {
    pub fn roots(&self) -> Vec<Output<H>> {
        self.diagonals
            .iter()
            .map(|tree| tree.last().unwrap()[0].clone())
            .collect()
    }
}

pub fn build_index<F: PcsField, H: Hash>(pp: &QABaseProverParams<F, H>) -> IndexProver<H> {
    let tail = &pp.basefold_prover_param;
    assert_eq!(pp.inverse_rate, 2);
    let (rate, _, terminal) = tail.benchmark_parameters();
    assert_eq!((rate, terminal), (1, 0));
    IndexProver {
        diagonals: folding::diagonal_trees::<F, H>(tail),
    }
}

fn sample_columns(length: usize, count: usize, tr: &mut impl UniformIndexTranscript) -> Vec<usize> {
    // Floyd's algorithm replaces a collision by the newly introduced position.
    assert!((1..=length).contains(&count));
    let mut selected = HashSet::with_capacity(count);
    for j in length - count..length {
        let candidate = tr.squeeze_index(j + 1);
        if !selected.insert(candidate) {
            selected.insert(j);
        }
    }
    let mut selected = selected.into_iter().collect::<Vec<_>>();
    selected.sort_unstable();
    selected
}

fn selector_claims<F: PcsField>(columns: &[Vec<F>], r: &[F], z: &[F], tau: F) -> [F; 2] {
    let mut sums = [F::ZERO; 2];
    for (column, weight) in columns.iter().zip(powers(tau, columns.len())) {
        let (u, q) = fold_opened_column_pair(column, r, z);
        sums[0] += u * weight;
        sums[1] += q * weight;
    }
    sums
}

fn variable<F: PcsField>(index: usize) -> Expression<F> {
    Expression::Polynomial(Query::new(index, Rotation::cur()))
}

fn append_selector<F: PcsField>(claims: &mut Vec<Claim<F>>, point: &[F], values: &[F]) {
    for block in 0..2 {
        claims.push((block, point.to_vec(), values[2 * block]));
        claims.push((2 + block, point.to_vec(), values[2 * block + 1]));
    }
}

fn append_wht<F: PcsField>(
    claims: &mut Vec<Claim<F>>,
    gamma: &[F],
    parity: [F; 2],
    e2: &[F],
    e3: &[F],
    endpoint: [F; 3],
    right: &[F],
    value: F,
) {
    claims.extend([
        (1, gamma.to_vec(), parity[0]),
        (3, gamma.to_vec(), parity[1]),
        (0, e3.to_vec(), endpoint[0]),
        (2, e3.to_vec(), endpoint[1]),
        (4, e2.to_vec(), endpoint[2]),
        (2, right.to_vec(), value),
    ]);
}

fn batch_weights<F: PcsField>(claims: &[Claim<F>], tr: &mut impl FieldTranscript<F>) -> Vec<F> {
    debug_assert_eq!(claims.len(), CLAIMS);
    let coordinates = tr.squeeze_challenges(claims.len().next_power_of_two().ilog2() as usize);
    claims
        .iter()
        .enumerate()
        .map(|(a, _)| equality_mle_eval_at_index(a, coordinates.len(), &coordinates))
        .collect()
}

fn batch_coefficients<F: PcsField>(claims: &[Claim<F>], weights: &[F], point: &[F]) -> [F; 5] {
    let mut coefficients = [F::ZERO; 5];
    for ((j, x, _), &weight) in claims.iter().zip(weights) {
        coefficients[*j] += weight * eq_xy_eval(x, point);
    }
    coefficients
}

pub fn prove<F, H>(
    pp: &QABaseProverParams<F, H>,
    index: &IndexProver<H>,
    word: &impl QACodewordRows<F>,
    commitment: &QABaseCommitment<F, H, impl QACodewordColumns<F>>,
    left: &[F],
    right: &[F],
    value: F,
    tr: &mut (impl TranscriptWrite<Output<H>, F> + UniformIndexTranscript),
) -> Result<(), Error>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    let n2 = pp.num_vars;
    let length = 2 << n2;
    let r = tr.squeeze_challenges(pp.num_rows);
    let z = qabase_row_weights_from_z_left(pp.num_rows, left);
    let (v, p) = linear_combine_rows_pair_parallel(word, &r, &z)?;
    let data = commit_endpoint_instances_with_basefold(pp, vec![v, p], tr)?;
    let blocks = &data.polys;
    let mut claims = Vec::with_capacity(CLAIMS);

    let indices = sample_columns(length, pp.num_queries, tr);
    let columns = write_column_multiproof::<F, H>(commitment, &indices, tr)?;
    let tau = tr.squeeze_challenge();
    let mut h = vec![F::ZERO; length];
    for (&i, weight) in indices.iter().zip(powers(tau, indices.len())) {
        h[i] = weight;
    }
    let h = MultilinearPolynomial::new(h);
    let u = MultilinearPolynomial::new([blocks[0].evals(), blocks[1].evals()].concat());
    let q = MultilinearPolynomial::new([blocks[2].evals(), blocks[3].evals()].concat());
    let selector = variable::<F>(0) * variable::<F>(1);
    let (point, _) = Sc::<F>::prove_shared_pair(
        n2 + 1,
        [
            VirtualPolynomial::new(&selector, [&h, &u], &[], &[]),
            VirtualPolynomial::new(&selector, [&h, &q], &[], &[]),
        ],
        selector_claims(&columns, &r, &z, tau),
        tr,
    )?;
    drop((h, u, q, columns));
    let s = &point[..n2];
    let selected = [0, 2, 1, 3].map(|i| eval_poly(&blocks[i], s));
    tr.write_field_elements(&selected)?;
    append_selector(&mut claims, s, &selected);

    let gamma = tr.squeeze_challenges(n2);
    let _alpha: F = tr.squeeze_challenge(); // The sole parity block has weight alpha^0.
    let parity = [eval_poly(&blocks[1], &gamma), eval_poly(&blocks[3], &gamma)];
    tr.write_field_elements(&parity)?;
    let [v_hat, p_hat]: [Vec<F>; 2] = data.middle_evals.try_into().unwrap();
    let v_hat = MultilinearPolynomial::new(v_hat);
    let p_hat = MultilinearPolynomial::new(p_hat);
    let kernel = MultilinearPolynomial::new(hadamard_tensor_mle_evals_on_hypercube(&gamma));
    let outer = variable::<F>(0) * variable::<F>(1) * variable::<F>(2);
    let e = &pp.e_polys[0];
    let (e2, terminal) = Sc::<F>::prove_shared_pair(
        n2,
        [
            VirtualPolynomial::new(&outer, [&kernel, e, &v_hat], &[], &[]),
            VirtualPolynomial::new(&outer, [&kernel, e, &p_hat], &[], &[]),
        ],
        parity,
        tr,
    )?;
    drop((kernel, v_hat, p_hat));

    let e_value = eval_poly(e, &e2);
    let coefficient = e_value * hadamard_tensor_mle_eval(&gamma, &e2);
    let mut kernel = hadamard_tensor_mle_evals_on_hypercube(&e2);
    kernel.par_iter_mut().for_each(|v| *v *= coefficient);
    let kernel = MultilinearPolynomial::new(kernel);
    let inner = variable::<F>(0) * variable::<F>(1);
    let (e3, _) = Sc::<F>::prove_shared_pair(
        n2,
        [
            VirtualPolynomial::new(&inner, [&kernel, &blocks[0]], &[], &[]),
            VirtualPolynomial::new(&inner, [&kernel, &blocks[2]], &[], &[]),
        ],
        terminal,
        tr,
    )?;
    let endpoint = [
        eval_poly(&blocks[0], &e3),
        eval_poly(&blocks[2], &e3),
        e_value,
    ];
    tr.write_field_elements(&endpoint)?;
    append_wht(
        &mut claims,
        &gamma,
        parity,
        &e2,
        &e3,
        endpoint,
        right,
        value,
    );

    let weights = batch_weights(&claims, tr);
    let points = claims.iter().map(|(_, x, _)| x.clone()).collect::<Vec<_>>();
    let sources = [&blocks[0], &blocks[1], &blocks[2], &blocks[3], e];
    let expression = claims
        .iter()
        .zip(&weights)
        .enumerate()
        .map(|(a, ((j, _, _), &w))| Expression::<F>::eq_xy(a) * variable::<F>(*j) * w)
        .sum();
    let sum = claims
        .iter()
        .zip(&weights)
        .map(|((_, _, v), &w)| *v * w)
        .sum();
    let (xi, source_evals) = Sc::<F>::prove(
        &(),
        n2,
        VirtualPolynomial::new(&expression, sources, &[], &points),
        sum,
        tr,
    )?;
    let coefficients = batch_coefficients(&claims, &weights, &xi);
    let virtual_eval = inner_product(&coefficients, &source_evals);
    let comms = data
        .commitments
        .block_commitments
        .iter()
        .chain(pp.e_commitments.iter())
        
        .collect::<Vec<_>>();
    let tail = &pp.basefold_prover_param;
    folding::open(
        tail,
        &comms,
        &coefficients,
        &xi,
        virtual_eval,
        &index.diagonals,
        tr,
    )
}

pub fn verify<F, H>(
    vp: &QABaseVerifierParams<F, H>,
    diagonal_roots: &[Output<H>],
    root: &Output<H>,
    left: &[F],
    right: &[F],
    value: F,
    tr: &mut (impl TranscriptRead<Output<H>, F> + UniformIndexTranscript),
) -> Result<(), Error>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    let reject = |stage: &str| Error::InvalidPcsOpen(format!("Quasar D3 {stage}"));
    if &tr.read_commitment()? != root {
        return Err(reject("column root mismatch"));
    }
    let n2 = vp.num_vars;
    let length = 2 << n2;
    let r = tr.squeeze_challenges(vp.num_rows);
    let z = qabase_row_weights_from_z_left(vp.num_rows, left);
    let commitments = folding::read_online_commitments::<F, H>(tr)?;
    let indices = sample_columns(length, vp.num_queries, tr);
    let columns = read_column_multiproof::<F, H>(root, length, vp.num_rows, &indices, tr)?;
    let tau = tr.squeeze_challenge();
    let (point, terminal) =
        Sc::<F>::verify_shared_pair(n2 + 1, 2, selector_claims(&columns, &r, &z, tau), tr)?;
    let selected = tr.read_field_elements(4)?;
    let h: F = indices
        .iter()
        .zip(powers(tau, indices.len()))
        .map(|(&i, weight)| weight * equality_mle_eval_at_index(i, n2 + 1, &point))
        .sum();
    let b = point[n2];
    for branch in 0..2 {
        let reconstructed = selected[branch] * (F::ONE - b) + selected[branch + 2] * b;
        if terminal[branch] != h * reconstructed {
            return Err(reject("selector terminal mismatch"));
        }
    }
    let mut claims = Vec::with_capacity(CLAIMS);
    append_selector(&mut claims, &point[..n2], &selected);

    let gamma = tr.squeeze_challenges(n2);
    let _alpha: F = tr.squeeze_challenge();
    let parity: [F; 2] = tr.read_field_elements(2)?.try_into().unwrap();
    let (e2, terminal) = Sc::<F>::verify_shared_pair(n2, 3, parity, tr)?;
    let (e3, terminal) = Sc::<F>::verify_shared_pair(n2, 2, terminal, tr)?;
    let endpoint: [F; 3] = tr.read_field_elements(3)?.try_into().unwrap();
    let kernel = hadamard_tensor_mle_eval(&gamma, &e2) * hadamard_tensor_mle_eval(&e2, &e3);
    for branch in 0..2 {
        if terminal[branch] != kernel * endpoint[2] * endpoint[branch] {
            return Err(reject("inner WHT terminal mismatch"));
        }
    }
    append_wht(
        &mut claims,
        &gamma,
        parity,
        &e2,
        &e3,
        endpoint,
        right,
        value,
    );

    let weights = batch_weights(&claims, tr);
    let sum = claims
        .iter()
        .zip(&weights)
        .map(|((_, _, v), &w)| *v * w)
        .sum();
    let (virtual_eval, xi) = Sc::<F>::verify_online(n2, 2, sum, tr)?;
    let coefficients = batch_coefficients(&claims, &weights, &xi);
    let comms = commitments
        .iter()
        .chain(vp.e_commitments.iter())
        .collect::<Vec<_>>();
    let tail = &vp.basefold_verifier_param;
    folding::verify(
        tail,
        &comms,
        &coefficients,
        &xi,
        virtual_eval,
        diagonal_roots,
        tr,
    )
}
