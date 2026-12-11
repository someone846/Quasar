#![allow(clippy::too_many_arguments)]

pub mod d3;

use crate::util::pcs_field::PcsField;
use crate::{
    pcs::multilinear::{
        BasefoldExtParams,
    },
    pcs::{Evaluation, Point, PolynomialCommitmentScheme},
    poly::multilinear::MultilinearPolynomial,
    util::{
        arithmetic::{inner_product, BatchInvert, Field},
        hash::{Hash, Output, Update},
        transcript::{
            FieldTranscript, FieldTranscriptRead, FieldTranscriptWrite, TranscriptRead,
            TranscriptWrite,
        },
        Deserialize, DeserializeOwned, Serialize,
    },
    Error,
};

use rayon::prelude::*;
use super::basefold::{Basefold, BasefoldCommitment, BasefoldParams,
    BasefoldProverParams, BasefoldVerifierParams};
use std::{
    marker::PhantomData,
    slice,
    sync::Arc,
    time::{Duration, Instant},
};

use crate::piop::sum_check::{
    classic::{ClassicSumCheck, EvaluationsProver},
    SumCheck as _, VirtualPolynomial,
};
use crate::util::expression::{Expression, Query, Rotation};

pub type CommitmentChunk<H> = Output<H>;

const QABASE_BASEFOLD_RATE: usize = 1;

// =============================================================================
// Security parameter selection
// =============================================================================

#[derive(Clone, Debug)]
pub struct QABaseSecurityConfig {
    pub total_log_size: usize,
    pub log_rows: usize,
    pub inverse_rate: usize,
    pub field_bits: usize,
    pub security_bits: usize,
    pub distance_failure_bits: usize,
}

impl QABaseSecurityConfig {
    pub fn row_log_size(&self) -> usize {
        assert!(self.total_log_size >= self.log_rows);
        self.total_log_size - self.log_rows
    }

    pub fn num_rows(&self) -> usize {
        1usize << self.log_rows
    }

    pub fn row_size(&self) -> usize {
        1usize << self.row_log_size()
    }

    pub fn distance(&self) -> f64 {
        qabase_distance_lower_bound(
            self.row_log_size(),
            self.inverse_rate,
            self.field_bits,
            self.distance_failure_bits,
        )
    }

    pub fn num_queries(&self) -> usize {
        qabase_queries_from_distance(self.distance(), self.security_bits)
    }
}

pub fn qabase_gp(delta: f64, field_bits: usize) -> f64 {
    assert!(delta > 0.0 && delta < 1.0);
    let bits = field_bits as f64;
    1.0 - delta + (delta * delta.log2() + (1.0 - delta) * (1.0 - delta).log2()) / bits
}

fn log2_add(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    if !m.is_finite() {
        return m;
    }
    m + ((2.0f64).powf(a - m) + (2.0f64).powf(b - m)).log2()
}

pub fn qabase_distance_failure_log2(
    delta: f64,
    row_log_size: usize,
    inverse_rate: usize,
    field_bits: usize,
) -> f64 {
    let c = inverse_rate;
    assert!(c >= 2);

    let log_n = row_log_size as f64;
    let log_p = field_bits as f64;
    let log_p_minus_one = field_bits as f64;
    let eps = qabase_gp(delta, field_bits) - (1.0 + log_n / log_p) / (c as f64);

    if eps <= 0.0 {
        return f64::INFINITY;
    }

    let denom_log = if log_p * (c as f64) * eps < 60.0 {
        let x = log_p * (c as f64) * eps;
        (-(-std::f64::consts::LN_2 * x).exp_m1()).log2()
    } else {
        0.0
    };

    let log_term1_a = ((c * (c - 1)) as f64 / 2.0).log2() + log_n - 2.0 * log_p;
    let threshold1 = (((c - 1) as f64) / ((c as f64) * delta)).ceil();
    let log_term1_b = -log_p * threshold1 * (c as f64) * eps - denom_log - log_p_minus_one;
    let log_bound1 = log2_add(log_term1_a, log_term1_b);

    let log_term2_a = (c as f64).log2() + log_n - log_p;
    let threshold2 = (1.0 / delta).ceil();
    let log_term2_b = -log_p * threshold2 * (c as f64) * eps - denom_log - log_p_minus_one;
    let log_bound2 = log2_add(log_term2_a, log_term2_b);

    log_bound1.min(log_bound2)
}

pub fn qabase_distance_lower_bound(
    row_log_size: usize,
    inverse_rate: usize,
    field_bits: usize,
    failure_bits: usize,
) -> f64 {
    let target_log2 = -(failure_bits as f64);
    let mut lo = 1e-9f64;
    let mut hi = 1.0 - 1e-9f64;

    for _ in 0..100 {
        let mid = (lo + hi) * 0.5;
        let failure_log2 =
            qabase_distance_failure_log2(mid, row_log_size, inverse_rate, field_bits);
        if failure_log2 <= target_log2 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

pub fn qabase_queries_from_distance(delta: f64, security_bits: usize) -> usize {
    assert!(delta > 0.0 && delta < 1.0);
    let denom = -(1.0 - delta / 3.0).log2();
    ((security_bits as f64) / denom).ceil() as usize
}

pub fn setup_from_security_config<F, H>(
    cfg: &QABaseSecurityConfig,
    rng: impl rand_chacha::rand_core::RngCore,
) -> QABaseParams<F>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    let delta = cfg.distance();
    let num_queries = qabase_queries_from_distance(delta, cfg.security_bits);
    println!(
        "Quasar security config: total=2^{}, row=2^{}, rows={}, c={}, delta={:.6}, queries={}",
        cfg.total_log_size,
        cfg.row_log_size(),
        cfg.num_rows(),
        cfg.inverse_rate,
        delta,
        num_queries,
    );
    setup::<F, H>(
        cfg.row_size(),
        1,
        rng,
        Some(cfg.num_rows()),
        Some(cfg.inverse_rate),
        Some(num_queries),
    )
}

// =============================================================================
// BaseFold configuration
// =============================================================================

#[derive(Clone, Copy, Debug)]
pub struct QABaseFoldConfig;

impl BasefoldExtParams for QABaseFoldConfig {
    fn get_reps() -> usize {
        249
    }

    fn get_rate() -> usize {
        QABASE_BASEFOLD_RATE
    }

    fn get_basecode_rounds() -> usize {
        0
    }

    fn get_rs_basecode() -> bool {
        false
    }

    fn get_code_type() -> String {
        "random".to_string()
    }
}

// =============================================================================
// QA encoding
// =============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound(serialize = "F: Serialize", deserialize = "F: DeserializeOwned"))]
pub struct QAParams<F: PcsField> {
    pub inverse_rate: usize,
    pub e: Vec<Vec<F>>,
}

impl<F: PcsField> QAParams<F> {
    pub fn new_random(
        msg_len: usize,
        inverse_rate: usize,
        rng: &mut impl rand_chacha::rand_core::RngCore,
    ) -> Self {
        assert!(msg_len.is_power_of_two());
        assert!(inverse_rate >= 2 && inverse_rate.is_power_of_two());
        let e = (0..inverse_rate - 1)
            .map(|_| {
                (0..msg_len)
                    .map(|_| F::random(&mut *rng))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        Self { inverse_rate, e }
    }
}

pub fn wht<F: Field>(x: &mut [F]) {
    if super::quasar_gpu::wht(x) { return; }
    let len = x.len();
    assert!(len.is_power_of_two());
    let mut step = 1usize;
    while 2 * step <= len {
        let chunk_len = 2 * step;
        for chunk in x.chunks_exact_mut(chunk_len) {
            let (left, right) = chunk.split_at_mut(step);
            for (l, r) in left.iter_mut().zip(right.iter_mut()) {
                let u = *l;
                let v = *r;
                *l = u + v;
                *r = u - v;
            }
        }
        step <<= 1;
    }
}

pub fn wht_parallel<F>(x: &mut [F])
where
    F: Field + Send + Sync,
{
    let len = x.len();
    assert!(len.is_power_of_two());

    let num_threads = rayon::current_num_threads();
    let mut step = 1usize;
    while 2 * step <= len {
        let chunk_len = 2 * step;
        let num_chunks = len / chunk_len;

        if num_chunks >= 4 * num_threads {
            x.par_chunks_mut(chunk_len).for_each(|chunk| {
                let (left, right) = chunk.split_at_mut(step);
                for j in 0..step {
                    let u = left[j];
                    let v = right[j];
                    left[j] = u + v;
                    right[j] = u - v;
                }
            });
        } else if step >= 1024 {
            x.chunks_mut(chunk_len).for_each(|chunk| {
                let (left, right) = chunk.split_at_mut(step);
                left.par_iter_mut()
                    .zip(right.par_iter_mut())
                    .for_each(|(l, r)| {
                        let u = *l;
                        let v = *r;
                        *l = u + v;
                        *r = u - v;
                    });
            });
        } else {
            for chunk in x.chunks_mut(chunk_len) {
                let (left, right) = chunk.split_at_mut(step);
                for j in 0..step {
                    let u = left[j];
                    let v = right[j];
                    left[j] = u + v;
                    right[j] = u - v;
                }
            }
        }
        step <<= 1;
    }
}

/// Commitment-only encoder.  It never constructs the old `QAWitness`.
pub fn qa_encode_codeword_only<F>(msg: &[F], params: &QAParams<F>) -> Vec<F>
where
    F: PcsField,
{
    let n = msg.len();
    let rho = params.inverse_rate;
    assert!(n.is_power_of_two());
    assert_eq!(params.e.len(), rho - 1);

    let mut middle = msg.to_vec();
    wht(&mut middle);

    let mut codeword = Vec::with_capacity(rho * n);
    codeword.extend_from_slice(msg);

    for i in 0..rho - 1 {
        let mut block = if i + 1 == rho - 1 {
            core::mem::take(&mut middle)
        } else {
            middle.clone()
        };
        for (x, e) in block.iter_mut().zip(params.e[i].iter()) {
            *x *= *e;
        }
        wht(&mut block);
        codeword.extend(block);
    }

    debug_assert_eq!(codeword.len(), rho * n);
    codeword
}

/// Build one endpoint-only GKR instance.
///
/// Returned endpoint polynomials own the input and parity blocks.  The only
/// non-endpoint witness retained is `middle = WHT(input)`.  There are no
/// scaled blocks and no concatenated codeword copy.
fn qa_encode_endpoint_instance<F>(
    input: Vec<F>,
    params: &QAParams<F>,
) -> (Vec<MultilinearPolynomial<F>>, Vec<F>)
where
    F: PcsField + Send + Sync,
{
    if let Some(result) = super::quasar_gpu::endpoint(&input, &params.e) { return result; }
    let n = input.len();
    let rho = params.inverse_rate;
    assert!(n.is_power_of_two());
    assert_eq!(params.e.len(), rho - 1);

    let mut middle = input.clone();
    wht_parallel(&mut middle);

    let parity_blocks = params
        .e
        .par_iter()
        .map(|coeffs| {
            let mut parity = middle.clone();
            parity
                .par_iter_mut()
                .zip(coeffs.par_iter())
                .for_each(|(x, e)| *x *= *e);
            wht_parallel(&mut parity);
            parity
        })
        .collect::<Vec<_>>();

    let mut blocks = Vec::with_capacity(rho);
    blocks.push(MultilinearPolynomial::new(input));
    blocks.extend(parity_blocks.into_iter().map(MultilinearPolynomial::new));
    debug_assert_eq!(blocks.len(), rho);
    (blocks, middle)
}

// =============================================================================
// Merkle helpers
// =============================================================================

fn hash_field_slice<H, F>(values: &[F]) -> Output<H>
where
    H: Hash,
    F: PcsField,
{
    let mut hasher = H::new();
    for value in values {
        hasher.update_field_element(value);
    }
    hasher.finalize_fixed()
}

fn hash_hash_pair<H>(left: &Output<H>, right: &Output<H>) -> Output<H>
where
    H: Hash,
{
    let mut hasher = H::new();
    hasher.update(left.as_ref());
    hasher.update(right.as_ref());
    hasher.finalize_fixed()
}

/// Column Merkle tree without a temporary `Vec<F>` for every leaf.
///
/// The previous implementation allocated one short vector per column.  At
/// total_k=28, c=2 this meant 2^23 heap allocations.  Streaming the row values
/// directly into the hasher preserves the exact leaf hash and Merkle root.
pub fn merkelize_long<H, F>(codeword: &impl QACodewordRows<F>) -> Vec<Vec<Output<H>>>
where
    H: Hash,
    F: PcsField,
{
    if super::quasar_gpu::current().is_some() {
        let rows = (0..codeword.num_rows()).map(|i| codeword.row(i)).collect::<Vec<_>>();
        if let Some(tree) = super::quasar_gpu::merkle::<F,H>(&rows, 1) { return tree; }
    }
    assert!(codeword.num_rows() > 0);
    let num_cols = codeword.num_cols();
    assert!(num_cols.is_power_of_two());
    for row_index in 0..codeword.num_rows() {
        assert_eq!(codeword.row(row_index).len(), num_cols);
    }

    let leaves = (0..num_cols)
        .into_par_iter()
        .map(|col| {
            let mut hasher = H::new();
            for row_index in 0..codeword.num_rows() {
                hasher.update_field_element(&codeword.row(row_index)[col]);
            }
            hasher.finalize_fixed()
        })
        .collect::<Vec<_>>();

    merkelize_from_leaves::<H>(leaves)
}

/// Builds all upper Merkle layers from externally computed leaf digests.
///
/// The hybrid CUDA backend hashes encoded columns on the GPU, transfers only
/// these fixed-size digests, and reuses this CPU reduction so the root, paths,
/// and proof format remain byte-for-byte compatible with the default backend.
pub fn merkelize_from_leaves<H>(leaves: Vec<Output<H>>) -> Vec<Vec<Output<H>>>
where
    H: Hash,
{
    if let Some(tree) = super::quasar_gpu::upper_merkle::<H>(&leaves) { return tree; }
    assert!(!leaves.is_empty());
    assert!(leaves.len().is_power_of_two());
    let mut tree = vec![leaves];
    while tree.last().expect("tree has leaves").len() > 1 {
        let prev = tree.last().expect("tree has previous layer");
        let next = prev
            .par_chunks_exact(2)
            .map(|pair| hash_hash_pair::<H>(&pair[0], &pair[1]))
            .collect::<Vec<_>>();
        tree.push(next);
    }
    tree
}

fn write_merkle_path<H, F>(
    tree: &[Vec<Output<H>>],
    index: usize,
    transcript: &mut impl TranscriptWrite<CommitmentChunk<H>, F>,
) -> Result<(), Error>
where
    H: Hash,
    F: PcsField,
{
    if tree.is_empty() || index >= tree[0].len() {
        return Err(Error::InvalidPcsOpen(
            "invalid Quasar Merkle path request".to_string(),
        ));
    }
    let mut idx = index;
    for nodes in tree.iter().take(tree.len() - 1) {
        let sibling_idx = if idx % 2 == 0 { idx + 1 } else { idx - 1 };
        transcript.write_commitment(&nodes[sibling_idx])?;
        idx >>= 1;
    }
    Ok(())
}

fn read_merkle_path<H, F>(
    num_leaves: usize,
    transcript: &mut impl TranscriptRead<CommitmentChunk<H>, F>,
) -> Result<Vec<Output<H>>, Error>
where
    H: Hash,
    F: PcsField,
{
    if !num_leaves.is_power_of_two() {
        return Err(Error::InvalidPcsOpen(
            "invalid Quasar Merkle leaf count".to_string(),
        ));
    }
    let depth = num_leaves.trailing_zeros() as usize;
    (0..depth)
        .map(|_| transcript.read_commitment())
        .collect::<Result<Vec<_>, _>>()
}

fn authenticate_merkle_path<H>(leaf: &Output<H>, path: &[Output<H>], index: usize) -> Output<H>
where
    H: Hash,
{
    let mut idx = index;
    let mut cur = leaf.clone();
    for sibling in path {
        cur = if idx % 2 == 0 {
            hash_hash_pair::<H>(&cur, sibling)
        } else {
            hash_hash_pair::<H>(sibling, &cur)
        };
        idx >>= 1;
    }
    cur
}

fn verify_merkle_path_with_leaf<H, F>(
    root: &Output<H>,
    opened_column: &[F],
    path: &[Output<H>],
    index: usize,
) -> bool
where
    H: Hash,
    F: PcsField,
{
    let leaf = hash_field_slice::<H, F>(opened_column);
    &authenticate_merkle_path::<H>(&leaf, path, index) == root
}

// One canonical set of columns and a shared authentication frontier. Keep the
// original challenge order (including repetitions) in the sumcheck weights.
fn write_column_multiproof<F: PcsField, H: Hash>(
    comm: &QABaseCommitment<F, H, impl QACodewordColumns<F>>,
    queries: &[usize],
    transcript: &mut impl TranscriptWrite<CommitmentChunk<H>, F>,
) -> Result<Vec<Vec<F>>, Error> {
    use crate::util::merkle_multiproof as mp;
    let unique = mp::indices(queries.iter().copied());
    let columns = comm.codeword.read_columns(&unique).map_err(Error::InvalidPcsOpen)?;
    for column in &columns { transcript.write_field_elements(column)?; }
    mp::write::<F,H>(&comm.codeword_tree, &unique, transcript)?;
    Ok(queries.iter().map(|i| columns[unique.binary_search(i).unwrap()].clone()).collect())
}

fn read_column_multiproof<F: PcsField, H: Hash>(
    root: &Output<H>, num_cols: usize, rows: usize, queries: &[usize],
    transcript: &mut impl TranscriptRead<CommitmentChunk<H>, F>,
) -> Result<Vec<Vec<F>>, Error> {
    use crate::util::merkle_multiproof as mp;
    let unique = mp::indices(queries.iter().copied());
    let columns = unique.iter().map(|_| transcript.read_field_elements(rows))
        .collect::<Result<Vec<_>,_>>()?;
    let leaves = unique.iter().zip(&columns)
        .map(|(&i,c)| (i, hash_field_slice::<H,F>(c))).collect();
    mp::read::<F,H>(root, num_cols, leaves, transcript)?;
    Ok(queries.iter().map(|i| columns[unique.binary_search(i).unwrap()].clone()).collect())
}

fn field_challenge_to_index<F>(challenge: &F, num_cols: usize) -> usize
where
    F: PcsField,
{
    assert!(num_cols > 0);
    let repr = challenge.to_repr();
    let bytes = repr.as_ref();
    let mut acc = 0usize;
    let take = core::cmp::min(bytes.len(), core::mem::size_of::<usize>());
    for (i, byte) in bytes.iter().take(take).enumerate() {
        acc |= (*byte as usize) << (8 * i);
    }
    acc % num_cols
}

// =============================================================================
// Parameters, setup, trim and matrix commitment
// =============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound(serialize = "F: Serialize", deserialize = "F: DeserializeOwned"))]
pub struct QABaseParams<F: PcsField> {
    pub qa_params: QAParams<F>,
    pub num_vars: usize,
    pub num_rows: usize,
    pub inverse_rate: usize,
    pub num_queries: usize,
    pub basefold_params: BasefoldParams<F>,
}

#[derive(Clone, Debug)]
pub struct QABaseProverParams<F: PcsField, H: Hash> {
    pub qa_params: Arc<QAParams<F>>,
    pub num_vars: usize,
    pub num_rows: usize,
    pub inverse_rate: usize,
    pub num_queries: usize,
    pub basefold_prover_param: BasefoldProverParams<F>,
    pub e_polys: Vec<MultilinearPolynomial<F>>,
    pub e_commitments: Arc<Vec<BasefoldCommitment<F, H>>>,
}

#[derive(Clone, Debug)]
pub struct QABaseVerifierParams<F: PcsField, H: Hash> {
    pub qa_params: Arc<QAParams<F>>,
    pub num_vars: usize,
    pub num_rows: usize,
    pub inverse_rate: usize,
    pub num_queries: usize,
    pub basefold_verifier_param: BasefoldVerifierParams<F>,
    pub e_commitments: Arc<Vec<BasefoldCommitment<F, H>>>,
}

/// Row-oriented access to an encoded QA matrix.
///
/// The default CPU commitment stores `Vec<Vec<F>>`.  CUDA implementations can
/// keep one contiguous pinned allocation and implement this trait without a
/// second host-side copy.
pub trait QACodewordRows<F>: Send + Sync {
    fn num_rows(&self) -> usize;
    fn num_cols(&self) -> usize;
    fn row(&self, row_index: usize) -> &[F];
    /// Optional device-resident implementation. Both weighted rows must use
    /// the same original message matrix and preserve the native field values.
    fn accelerated_row_combine(&self, _a: &[F], _b: &[F]) -> Option<Result<(Vec<F>, Vec<F>), String>> { None }
}

/// Column-oriented access used after Fiat--Shamir selects Merkle queries.
/// Device-resident implementations can gather and transfer only a requested
/// column instead of materializing the complete encoded matrix on the host.
pub trait QACodewordColumns<F>: Send + Sync {
    fn row_count(&self) -> usize;
    fn column_count(&self) -> usize;
    fn read_column(&self, column_index: usize) -> Result<Vec<F>, String>;
    fn read_columns(&self, indices: &[usize]) -> Result<Vec<Vec<F>>, String> {
        indices.iter().map(|&index| self.read_column(index)).collect()
    }
}

impl<F> QACodewordRows<F> for Vec<Vec<F>>
where
    F: Send + Sync,
{
    fn num_rows(&self) -> usize {
        self.len()
    }

    fn num_cols(&self) -> usize {
        self.first().map_or(0, Vec::len)
    }

    fn row(&self, row_index: usize) -> &[F] {
        &self[row_index]
    }
}

impl<F> QACodewordRows<F> for [Vec<F>]
where
    F: Send + Sync,
{
    fn num_rows(&self) -> usize {
        self.len()
    }

    fn num_cols(&self) -> usize {
        self.first().map_or(0, Vec::len)
    }

    fn row(&self, row_index: usize) -> &[F] {
        &self[row_index]
    }
}

impl<F> QACodewordColumns<F> for Vec<Vec<F>>
where
    F: Copy + Send + Sync,
{
    fn row_count(&self) -> usize {
        self.len()
    }

    fn column_count(&self) -> usize {
        self.first().map_or(0, Vec::len)
    }

    fn read_column(&self, column_index: usize) -> Result<Vec<F>, String> {
        if column_index >= self.first().map_or(0, Vec::len) {
            return Err("Quasar column index is out of bounds".to_owned());
        }
        Ok(self.iter().map(|row| row[column_index]).collect())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound(
    serialize = "F: Serialize, C: Serialize",
    deserialize = "F: DeserializeOwned, C: DeserializeOwned"
))]
pub struct QABaseCommitment<F, H, C = Vec<Vec<F>>>
where
    F: PcsField,
    H: Hash,
{
    pub codeword: C,
    pub codeword_tree: Vec<Vec<Output<H>>>,
    #[serde(skip)]
    field_marker: PhantomData<F>,
}

impl<F, H, C> QABaseCommitment<F, H, C>
where
    F: PcsField,
    H: Hash,
{
    pub fn into_codeword(self) -> C {
        self.codeword
    }

    /// Public root only: verification reads authentication paths from the
    /// proof and never needs the prover's field matrix or full Merkle tree.
    pub fn verifier_only(&self) -> QABaseCommitment<F,H,()> {
        QABaseCommitment {
            codeword: (),
            codeword_tree: vec![vec![self.codeword_tree.last().expect("Merkle tree")[0].clone()]],
            field_marker: PhantomData,
        }
    }
}

impl<F, H, C> AsRef<[Output<H>]> for QABaseCommitment<F, H, C>
where
    F: PcsField,
    H: Hash,
{
    fn as_ref(&self) -> &[Output<H>] {
        let root = &self.codeword_tree[self.codeword_tree.len() - 1][0];
        slice::from_ref(root)
    }
}

impl<F, H, C> AsRef<Output<H>> for QABaseCommitment<F, H, C>
where
    F: PcsField,
    H: Hash,
{
    fn as_ref(&self) -> &Output<H> {
        &self.codeword_tree[self.codeword_tree.len() - 1][0]
    }
}

pub fn setup<F, H>(
    poly_size: usize,
    _batch_size: usize,
    mut rng: impl rand_chacha::rand_core::RngCore,
    num_rows: Option<usize>,
    inverse_rate: Option<usize>,
    num_queries: Option<usize>,
) -> QABaseParams<F>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    assert!(poly_size.is_power_of_two());
    type Pcs<F, H> = Basefold<F, H, QABaseFoldConfig>;

    let num_queries = num_queries.unwrap_or(504);
    let num_rows = num_rows.unwrap_or(64);
    let inverse_rate = inverse_rate.unwrap_or(2);
    assert!(num_rows.is_power_of_two());
    assert!(inverse_rate >= 2 && inverse_rate.is_power_of_two());

    let num_vars = poly_size.trailing_zeros() as usize;
    let qa_params = QAParams::<F>::new_random(poly_size, inverse_rate, &mut rng);
    let basefold_params =
        Pcs::<F, H>::setup(poly_size, 1, &mut rng).expect("BaseFold setup failed");

    QABaseParams {
        qa_params,
        num_vars,
        num_rows,
        inverse_rate,
        num_queries,
        basefold_params,
    }
}

/// Controlled benchmark setup with explicit BaseFold rate, queries and terminal
/// message length. QA parameters and all online proof relations are unchanged.
pub fn setup_with_basefold_parameters<F, H>(
    poly_size: usize,
    num_rows: usize,
    inverse_rate: usize,
    num_queries: usize,
    basefold_log_rate: usize,
    basefold_queries: usize,
    terminal_log: usize,
    mut rng: impl rand_chacha::rand_core::RngCore,
) -> Result<QABaseParams<F>, Error>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    assert!(num_rows.is_power_of_two());
    let qa_params = QAParams::<F>::new_random(poly_size, inverse_rate, &mut rng);
    let basefold_params = Basefold::<F,H,QABaseFoldConfig>::setup_random_with_parameters(
        poly_size, basefold_log_rate, basefold_queries, terminal_log, &mut rng,
    )?;
    Ok(QABaseParams { qa_params, num_vars: poly_size.ilog2() as usize, num_rows,
        inverse_rate, num_queries, basefold_params })
}

pub fn trim<F, H>(
    param: &QABaseParams<F>,
    poly_size: usize,
    batch_size: usize,
) -> (QABaseProverParams<F, H>, QABaseVerifierParams<F, H>)
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    type Pcs<F, H> = Basefold<F, H, QABaseFoldConfig>;

    let (basefold_pp, basefold_vp) =
        Pcs::<F, H>::trim(&param.basefold_params, poly_size, batch_size)
            .expect("BaseFold trim failed");

    let e_polys = param
        .qa_params
        .e
        .iter()
        .cloned()
        .map(MultilinearPolynomial::new)
        .collect::<Vec<_>>();

    let now = Instant::now();
    let e_commitments = Arc::new(
        Pcs::<F, H>::batch_commit(&basefold_pp, e_polys.iter())
            .expect("failed to commit public QA coefficient polynomials"),
    );
    println!(
        "Quasar indexing E commitments {:?}, blocks {}",
        now.elapsed(),
        e_commitments.len(),
    );

    let qa_params = Arc::new(param.qa_params.clone());
    (
        QABaseProverParams {
            qa_params: qa_params.clone(),
            num_vars: param.num_vars,
            num_rows: param.num_rows,
            inverse_rate: param.inverse_rate,
            num_queries: param.num_queries,
            basefold_prover_param: basefold_pp,
            e_polys,
            e_commitments: e_commitments.clone(),
        },
        QABaseVerifierParams {
            qa_params,
            num_vars: param.num_vars,
            num_rows: param.num_rows,
            inverse_rate: param.inverse_rate,
            num_queries: param.num_queries,
            basefold_verifier_param: basefold_vp,
            e_commitments,
        },
    )
}

pub fn commit_and_write<F, H>(
    pp: &QABaseProverParams<F, H>,
    word: &(impl QACodewordRows<F> + ?Sized),
    transcript: &mut impl TranscriptWrite<CommitmentChunk<H>, F>,
) -> QABaseCommitment<F, H>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    assert_eq!(word.num_rows(), pp.num_rows);
    assert_eq!(word.num_cols(), 1usize << pp.num_vars);
    for i in 0..word.num_rows() {
        assert_eq!(word.row(i).len(), word.num_cols());
    }

    let now = Instant::now();
    let codeword = (0..word.num_rows())
        .into_par_iter()
        .map(|i| qa_encode_codeword_only(word.row(i), &pp.qa_params))
        .collect::<Vec<_>>();
    println!("degree {}, QA encode {:?}", pp.num_vars, now.elapsed(),);

    commit_encoded_and_write(pp, codeword, transcript)
}

/// Finish a Quasar commitment from an already encoded row matrix.
///
/// This is the shared CPU/CUDA boundary: both backends use the same column
/// hashing, Merkle tree, transcript write, opening logic, and proof format.
pub fn commit_encoded_and_write<F, H, C>(
    pp: &QABaseProverParams<F, H>,
    codeword: C,
    transcript: &mut impl TranscriptWrite<CommitmentChunk<H>, F>,
) -> QABaseCommitment<F, H, C>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
    C: QACodewordRows<F> + QACodewordColumns<F>,
{
    assert_eq!(QACodewordRows::num_rows(&codeword), pp.num_rows);
    assert_eq!(
        QACodewordRows::num_cols(&codeword),
        pp.inverse_rate * (1usize << pp.num_vars),
    );

    let now = Instant::now();
    let codeword_tree = merkelize_long::<H, F>(&codeword);
    println!(
        "degree {}, QA column Merkle {:?}",
        pp.num_vars,
        now.elapsed(),
    );

    commit_tree_and_write(pp, codeword, codeword_tree, transcript)
}

/// Finishes a Quasar commitment from an encoded-storage handle and a complete
/// Merkle tree. A hybrid backend uses this entry point after computing leaf
/// hashes outside Rust while retaining the standard CPU upper-tree reduction.
pub fn commit_tree_and_write<F, H, C>(
    pp: &QABaseProverParams<F, H>,
    codeword: C,
    codeword_tree: Vec<Vec<Output<H>>>,
    transcript: &mut impl TranscriptWrite<CommitmentChunk<H>, F>,
) -> QABaseCommitment<F, H, C>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
    C: QACodewordColumns<F>,
{
    assert_eq!(codeword.row_count(), pp.num_rows);
    assert_eq!(
        codeword.column_count(),
        pp.inverse_rate * (1usize << pp.num_vars),
    );
    assert!(!codeword_tree.is_empty());
    assert_eq!(codeword_tree[0].len(), codeword.column_count());
    assert_eq!(codeword_tree.last().expect("tree has a root").len(), 1);

    transcript
        .write_commitment(&codeword_tree[codeword_tree.len() - 1][0])
        .expect("failed to write Quasar root");

    QABaseCommitment {
        codeword,
        codeword_tree,
        field_marker: PhantomData,
    }
}

// =============================================================================
// Generic MLE helpers
// =============================================================================

fn log2_power_of_two(x: usize) -> usize {
    assert!(x.is_power_of_two());
    x.trailing_zeros() as usize
}

pub fn equality_mle_eval_at_index<F>(index: usize, num_vars: usize, point: &[F]) -> F
where
    F: PcsField,
{
    assert_eq!(point.len(), num_vars);
    assert!(index < (1usize << num_vars));
    let mut acc = F::ONE;
    for (i, r) in point.iter().enumerate() {
        acc *= if ((index >> i) & 1) == 1 {
            *r
        } else {
            F::ONE - *r
        };
    }
    acc
}

pub fn hadamard_tensor_mle_eval<F>(a: &[F], b: &[F]) -> F
where
    F: PcsField,
{
    assert_eq!(a.len(), b.len());
    let two = F::from(2u64);
    a.iter()
        .zip(b.iter())
        .fold(F::ONE, |acc, (x, y)| acc * (F::ONE - two * *x * *y))
}

pub fn hadamard_tensor_mle_evals_on_hypercube<F>(gamma: &[F]) -> Vec<F>
where
    F: PcsField,
{
    if let Some(values) = super::quasar_gpu::tensor(gamma, true) { return values; }
    let two = F::from(2u64);
    let mut evals = vec![F::ONE];
    for &g in gamma {
        let factor = F::ONE - two * g;
        let old_len = evals.len();
        evals.resize(old_len << 1, F::ZERO);
        for i in 0..old_len {
            evals[old_len + i] = evals[i] * factor;
        }
    }
    evals
}

/// For the unnormalized WHT, return `(C(r), phi(r))` such that
///
///     MLE(WHT(v), r) = C(r) * MLE(v, phi(r)).
///
/// Here `C(r) = product_j 2(1-r_j)` and
/// `phi(r)_j = (1-2r_j) / (2(1-r_j))`.  Coordinates use the same low-bit-first
/// ordering as the WHT and multilinear evaluation helpers.  The first sumcheck
/// samples challenges excluding one, so its points have nonzero denominators
/// over the odd-characteristic fields used by QA.  Invalid points return `None`.
fn hadamard_mle_change_of_point<F: PcsField>(point: &[F]) -> Option<(F, Vec<F>)> {
    let two = F::from(2u64);
    let mut denominators = point.iter().map(|r| two * (F::ONE - r)).collect::<Vec<_>>();
    if denominators
        .iter()
        .any(|denominator| *denominator == F::ZERO)
    {
        return None;
    }
    let scale = denominators
        .iter()
        .fold(F::ONE, |product, denominator| product * denominator);
    // One field inversion suffices for all coordinates.
    denominators.iter_mut().batch_invert();
    let input_point = point
        .iter()
        .zip(denominators)
        .map(|(r, inverse)| (F::ONE - two * r) * inverse)
        .collect();
    Some((scale, input_point))
}

pub fn eval_mle_from_evals<F>(evals: &[F], point: &[F]) -> F
where
    F: PcsField,
{
    assert!(evals.len().is_power_of_two());
    assert_eq!(evals.len(), 1usize << point.len());
    let poly = MultilinearPolynomial::new(evals.to_vec());
    poly.evaluate(point)
}

fn eval_poly<F: PcsField>(poly: &MultilinearPolynomial<F>, point: &[F]) -> F {
    poly.evaluate(point)
}

pub fn qabase_row_weights_from_z_left<F>(num_rows: usize, z_left: &[F]) -> Vec<F>
where
    F: PcsField,
{
    let log_rows = log2_power_of_two(num_rows);
    assert_eq!(z_left.len(), log_rows);
    (0..num_rows)
        .map(|i| equality_mle_eval_at_index(i, log_rows, z_left))
        .collect()
}

fn fold_opened_column_pair<F>(
    opened_column: &[F],
    proximity_weights: &[F],
    evaluation_weights: &[F],
) -> (F, F)
where
    F: PcsField,
{
    assert_eq!(opened_column.len(), proximity_weights.len());
    assert_eq!(opened_column.len(), evaluation_weights.len());
    let mut proximity = F::ZERO;
    let mut evaluation = F::ZERO;
    for ((value, r), z) in opened_column
        .iter()
        .zip(proximity_weights.iter())
        .zip(evaluation_weights.iter())
    {
        proximity += *r * *value;
        evaluation += *z * *value;
    }
    (proximity, evaluation)
}

/// One matrix scan computes both switched rows.
fn linear_combine_rows_pair_parallel<F>(
    rows: &(impl QACodewordRows<F> + ?Sized),
    weights_a: &[F],
    weights_b: &[F],
) -> Result<(Vec<F>, Vec<F>), Error>
where
    F: PcsField + Send + Sync,
{
    if let Some(result) = rows.accelerated_row_combine(weights_a, weights_b) { return result.map_err(Error::InvalidPcsOpen); }
    if super::quasar_gpu::current().is_some() {
        let flat = (0..rows.num_rows()).flat_map(|i| rows.row(i).iter().copied()).collect::<Vec<_>>();
        if let Some(result) = super::quasar_gpu::row_combine(&flat, rows.num_rows(), weights_a, weights_b) { return Ok(result); }
    }
    let num_rows = rows.num_rows();
    assert!(num_rows > 0);
    assert_eq!(num_rows, weights_a.len());
    assert_eq!(num_rows, weights_b.len());
    let row_len = rows.num_cols();
    for i in 0..num_rows {
        assert_eq!(rows.row(i).len(), row_len);
    }

    let mut out_a = vec![F::ZERO; row_len];
    let mut out_b = vec![F::ZERO; row_len];
    out_a
        .par_iter_mut()
        .zip(out_b.par_iter_mut())
        .enumerate()
        .for_each(|(j, (a, b))| {
            let mut acc_a = F::ZERO;
            let mut acc_b = F::ZERO;
            for i in 0..num_rows {
                let value = rows.row(i)[j];
                acc_a += weights_a[i] * value;
                acc_b += weights_b[i] * value;
            }
            *a = acc_a;
            *b = acc_b;
        });
    Ok((out_a, out_b))
}

/// Correct row-major variable split.
///
/// `eval_mle_from_evals` folds adjacent entries first, hence its first
/// coordinates address the low bits.  For row-major flattening
/// `flat[row * row_size + col]`, low bits are column variables.
pub fn qabase_split_evaluation_point<F>(
    point: &[F],
    num_rows: usize,
    num_vars: usize,
) -> (Vec<F>, Vec<F>)
where
    F: PcsField,
{
    let log_rows = log2_power_of_two(num_rows);
    assert_eq!(point.len(), num_vars + log_rows);
    let z_right = point[..num_vars].to_vec();
    let z_left = point[num_vars..].to_vec();
    (z_left, z_right)
}

// =============================================================================
// Endpoint-only BaseFold data and opening accumulator
// =============================================================================

#[derive(Clone, Debug)]
pub struct QABaseEndpointCommitments<F, H>
where
    F: PcsField,
    H: Hash,
{
    pub num_instances: usize,
    pub block_commitments: Vec<BasefoldCommitment<F, H>>,
}

pub struct QABaseEndpointProverData<F, H>
where
    F: PcsField,
    H: Hash,
{
    pub commitments: QABaseEndpointCommitments<F, H>,
    pub polys: Vec<MultilinearPolynomial<F>>,
    /// `WHT(input_b)`, moved into the outer sumcheck and then released.
    pub middle_evals: Vec<Vec<F>>,
}

#[derive(Clone, Debug)]
pub struct QABaseTwoLayerGkrLayout {
    pub rho: usize,
    pub num_instances: usize,
    pub block_starts: Vec<usize>,
    pub e_start: usize,
}

impl QABaseTwoLayerGkrLayout {
    pub fn block_poly_index(&self, instance: usize, block: usize) -> usize {
        assert!(instance < self.num_instances && block < self.rho);
        self.block_starts[instance] + block
    }

    pub fn e_poly_index(&self, i: usize) -> usize {
        assert!(i + 1 < self.rho);
        self.e_start + i
    }
}

fn commit_endpoint_instances_with_basefold<F, H>(
    pp: &QABaseProverParams<F, H>,
    inputs: Vec<Vec<F>>,
    transcript: &mut impl TranscriptWrite<CommitmentChunk<H>, F>,
) -> Result<QABaseEndpointProverData<F, H>, Error>
where
    F: PcsField + Serialize + DeserializeOwned + Send + Sync,
    H: Hash,
{
    commit_endpoint_instances_with_basefold_profiled(pp, inputs, transcript)
        .map(|(data, _, _)| data)
}

/// Separately measure QA endpoint encoding and the native BaseFold commitments.
fn commit_endpoint_instances_with_basefold_profiled<F, H>(
    pp: &QABaseProverParams<F, H>,
    inputs: Vec<Vec<F>>,
    transcript: &mut impl TranscriptWrite<CommitmentChunk<H>, F>,
) -> Result<(QABaseEndpointProverData<F, H>, Duration, Duration), Error>
where
    F: PcsField + Serialize + DeserializeOwned + Send + Sync,
    H: Hash,
{
    let encode_start = Instant::now();
    type Pcs<F, H> = Basefold<F, H, QABaseFoldConfig>;

    let num_instances = inputs.len();
    if num_instances == 0 {
        return Err(Error::InvalidPcsOpen(
            "Quasar needs at least one endpoint instance".to_string(),
        ));
    }

    let gpu = super::quasar_gpu::current();
    let encoded = inputs
        .into_par_iter()
        .map(|input| super::quasar_gpu::inherit(&gpu, || qa_encode_endpoint_instance(input, &pp.qa_params)))
        .collect::<Vec<_>>();

    let mut polys = Vec::with_capacity(num_instances * pp.inverse_rate);
    let mut middle_evals = Vec::with_capacity(num_instances);
    for (blocks, middle) in encoded {
        if blocks.len() != pp.inverse_rate {
            return Err(Error::InvalidPcsOpen(
                "wrong Quasar endpoint block count".to_string(),
            ));
        }
        polys.extend(blocks);
        middle_evals.push(middle);
    }

    let encode_time = encode_start.elapsed();
    let commit_start = Instant::now();
    let commitments =
        Pcs::<F, H>::batch_commit_and_write(&pp.basefold_prover_param, polys.iter(), transcript)?;

    let commit_time = commit_start.elapsed();

    if commitments.len() != polys.len() {
        return Err(Error::InvalidPcsOpen(
            "wrong BaseFold endpoint commitment count".to_string(),
        ));
    }

    Ok((
        QABaseEndpointProverData {
            commitments: QABaseEndpointCommitments {
                num_instances,
                block_commitments: commitments,
            },
            polys,
            middle_evals,
        },
        encode_time,
        commit_time,
    ))
}

fn read_endpoint_block_commitments<F, H>(
    vp: &QABaseVerifierParams<F, H>,
    num_instances: usize,
    transcript: &mut impl TranscriptRead<CommitmentChunk<H>, F>,
) -> Result<QABaseEndpointCommitments<F, H>, Error>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    type Pcs<F, H> = Basefold<F, H, QABaseFoldConfig>;
    let count = num_instances * vp.inverse_rate;
    let commitments =
        Pcs::<F, H>::read_commitments(&vp.basefold_verifier_param, count, transcript)?;
    if commitments.len() != count {
        return Err(Error::InvalidPcsOpen(
            "wrong endpoint commitment count".to_string(),
        ));
    }
    Ok(QABaseEndpointCommitments {
        num_instances,
        block_commitments: commitments,
    })
}

pub struct QABaseProverOpeningAccumulator<'a, F, H>
where
    F: PcsField,
    H: Hash,
{
    pub polys: Vec<&'a MultilinearPolynomial<F>>,
    pub comms: Vec<&'a BasefoldCommitment<F, H>>,
    pub points: Vec<Point<F, MultilinearPolynomial<F>>>,
    pub evals: Vec<Evaluation<F>>,
}

pub struct QABaseVerifierOpeningAccumulator<'a, F, H>
where
    F: PcsField,
    H: Hash,
{
    pub comms: Vec<&'a BasefoldCommitment<F, H>>,
    pub points: Vec<Point<F, MultilinearPolynomial<F>>>,
    pub evals: Vec<Evaluation<F>>,
}

fn build_two_layer_gkr_prover_accumulator<'a, F, H>(
    endpoint_data: &'a QABaseEndpointProverData<F, H>,
    pp: &'a QABaseProverParams<F, H>,
) -> (
    QABaseProverOpeningAccumulator<'a, F, H>,
    QABaseTwoLayerGkrLayout,
)
where
    F: PcsField,
    H: Hash,
{
    let rho = pp.inverse_rate;
    let k = endpoint_data.commitments.num_instances;
    assert_eq!(endpoint_data.polys.len(), k * rho);

    let mut polys = Vec::with_capacity(k * rho + rho - 1);
    polys.extend(endpoint_data.polys.iter());
    polys.extend(pp.e_polys.iter());

    let mut comms = Vec::with_capacity(k * rho + rho - 1);
    comms.extend(endpoint_data.commitments.block_commitments.iter());
    comms.extend(pp.e_commitments.iter());

    let layout = QABaseTwoLayerGkrLayout {
        rho,
        num_instances: k,
        block_starts: (0..k).map(|b| b * rho).collect(),
        e_start: k * rho,
    };

    (
        QABaseProverOpeningAccumulator {
            polys,
            comms,
            points: Vec::new(),
            evals: Vec::new(),
        },
        layout,
    )
}

fn build_two_layer_gkr_verifier_accumulator<'a, F, H>(
    endpoints: &'a QABaseEndpointCommitments<F, H>,
    vp: &'a QABaseVerifierParams<F, H>,
) -> (
    QABaseVerifierOpeningAccumulator<'a, F, H>,
    QABaseTwoLayerGkrLayout,
)
where
    F: PcsField,
    H: Hash,
{
    let rho = vp.inverse_rate;
    let k = endpoints.num_instances;

    let mut comms = Vec::with_capacity(k * rho + rho - 1);
    comms.extend(endpoints.block_commitments.iter());
    comms.extend(vp.e_commitments.iter());

    let layout = QABaseTwoLayerGkrLayout {
        rho,
        num_instances: k,
        block_starts: (0..k).map(|b| b * rho).collect(),
        e_start: k * rho,
    };

    (
        QABaseVerifierOpeningAccumulator {
            comms,
            points: Vec::new(),
            evals: Vec::new(),
        },
        layout,
    )
}

/// Intern identical opening points so BaseFold can merge claims at the same
/// point instead of receiving one duplicate point entry per polynomial.
fn push_basefold_opening_claim<F>(
    points: &mut Vec<Point<F, MultilinearPolynomial<F>>>,
    evals: &mut Vec<Evaluation<F>>,
    poly_index: usize,
    point: Vec<F>,
    value: F,
) where
    F: PcsField,
{
    let point_index = match points.iter().position(|existing| existing == &point) {
        Some(index) => index,
        None => {
            points.push(point);
            points.len() - 1
        }
    };
    evals.push(Evaluation::new(poly_index, point_index, value));
}

// =============================================================================
// GKR certification with a WHT change of evaluation point
// =============================================================================

/// Restrict only the first GKR sumcheck's challenges to F \ {1}.
///
/// Each rejected draw advances the underlying Fiat--Shamir transcript, and
/// both parties repeat the same rejection sampling after each round message.
/// Field messages are forwarded unchanged.  Other protocol challenges retain
/// their original distribution because this adapter is scoped to that one
/// sumcheck.  With uniform field draws, its degree-three sumcheck error bound
/// is 3m / (|F| - 1).
struct NonOneChallengeTranscript<'a, T>(&'a mut T);

impl<F: PcsField, T: FieldTranscript<F>> FieldTranscript<F> for NonOneChallengeTranscript<'_, T> {
    fn squeeze_challenge(&mut self) -> F {
        loop {
            let challenge = self.0.squeeze_challenge();
            if challenge != F::ONE {
                return challenge;
            }
        }
    }

    fn common_field_element(&mut self, value: &F) -> Result<(), Error> {
        self.0.common_field_element(value)
    }
}

impl<F: PcsField, T: FieldTranscriptWrite<F>> FieldTranscriptWrite<F>
    for NonOneChallengeTranscript<'_, T>
{
    fn write_field_element(&mut self, value: &F) -> Result<(), Error> {
        self.0.write_field_element(value)
    }
}

impl<F: PcsField, T: FieldTranscriptRead<F>> FieldTranscriptRead<F>
    for NonOneChallengeTranscript<'_, T>
{
    fn read_field_element(&mut self) -> Result<F, Error> {
        self.0.read_field_element()
    }
}

#[derive(Clone, Debug)]
pub struct QABaseTwoLayerGkrProof<F: PcsField> {
    pub num_instances: usize,
    pub block_batch_challenge: F,
    pub instance_batch_challenge: F,
    pub gammas: Vec<Vec<Vec<F>>>,
    pub output_evals_at_gammas: Vec<Vec<F>>,
    pub claimed_output_batch: F,
    pub outer_point: Vec<F>,
    pub outer_terminal_eval: F,
    pub e_evals_at_outer_point: Vec<F>,
    pub instance_weights_at_outer_point: Vec<F>,
    /// Always true: restricted outer challenges ensure the WHT identity is
    /// defined.  Kept for callers of this existing proof metadata type.
    pub used_wht_change_of_point: bool,
    /// Input opening point `phi(outer_point)`; no second sumcheck is performed.
    pub inner_point: Vec<F>,
    pub input_evals_at_inner_point: Vec<F>,
    /// Outer terminal value, retained under its existing metadata field name.
    pub inner_terminal_eval: F,
}

fn powers<F: PcsField>(base: F, count: usize) -> Vec<F> {
    let mut out = Vec::with_capacity(count);
    let mut power = F::ONE;
    for _ in 0..count {
        out.push(power);
        power *= base;
    }
    out
}

fn qabase_gkr_instance_weights<F: PcsField>(
    gammas: &[Vec<Vec<F>>],
    block_powers: &[F],
    instance_powers: &[F],
    outer_point: &[F],
    e_evals: &[F],
) -> Vec<F> {
    gammas
        .iter()
        .enumerate()
        .map(|(b, per_instance)| {
            per_instance
                .iter()
                .enumerate()
                .fold(F::ZERO, |acc, (i, gamma)| {
                    acc + instance_powers[b]
                        * block_powers[i]
                        * hadamard_tensor_mle_eval(gamma, outer_point)
                        * e_evals[i]
                })
        })
        .collect()
}

fn prove_qabase_two_layer_gkr_batch<F, H>(
    pp: &QABaseProverParams<F, H>,
    endpoint_data: &mut QABaseEndpointProverData<F, H>,
    layout: &QABaseTwoLayerGkrLayout,
    transcript: &mut impl TranscriptWrite<CommitmentChunk<H>, F>,
) -> Result<QABaseTwoLayerGkrProof<F>, Error>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    type Sc<F> = ClassicSumCheck<EvaluationsProver<F>>;

    let k = layout.num_instances;
    let rho = layout.rho;
    let num_parity = rho - 1;
    let num_vars = pp.num_vars;
    if k == 0 || endpoint_data.middle_evals.len() != k {
        return Err(Error::InvalidPcsOpen(
            "invalid two-layer GKR instance count".to_string(),
        ));
    }

    let block_batch_challenge = transcript.squeeze_challenges(1)[0];
    let instance_batch_challenge = if k > 1 {
        transcript.squeeze_challenges(1)[0]
    } else {
        F::ONE
    };
    let block_powers = powers(block_batch_challenge, num_parity);
    let instance_powers = powers(instance_batch_challenge, k);

    let mut gammas = Vec::with_capacity(k);
    for _ in 0..k {
        let mut per_instance = Vec::with_capacity(num_parity);
        for _ in 0..num_parity {
            per_instance.push(transcript.squeeze_challenges(num_vars));
        }
        gammas.push(per_instance);
    }

    let mut output_evals_at_gammas = Vec::with_capacity(k);
    let mut claimed_output_batch = F::ZERO;
    for b in 0..k {
        let mut per_instance = Vec::with_capacity(num_parity);
        for i in 0..num_parity {
            let output_poly = &endpoint_data.polys[layout.block_poly_index(b, i + 1)];
            let value = eval_poly(output_poly, &gammas[b][i]);
            transcript.write_field_element(&value)?;
            claimed_output_batch += instance_powers[b] * block_powers[i] * value;
            per_instance.push(value);
        }
        output_evals_at_gammas.push(per_instance);
    }

    let v_start = 0usize;
    let h_start = k;
    let e_start = h_start + k * num_parity;
    let mut outer_owned_polys = Vec::with_capacity(e_start);

    // Move the only non-endpoint witness into the sumcheck.  It is released
    // immediately after the outer sumcheck.
    for middle in endpoint_data.middle_evals.iter_mut() {
        outer_owned_polys.push(MultilinearPolynomial::new(core::mem::take(middle)));
    }

    for b in 0..k {
        for i in 0..num_parity {
            let weight = instance_powers[b] * block_powers[i];
            let mut h = hadamard_tensor_mle_evals_on_hypercube(&gammas[b][i]);
            h.par_iter_mut().for_each(|value| *value *= weight);
            outer_owned_polys.push(MultilinearPolynomial::new(h));
        }
    }

    // The preprocessed E_i polynomials are borrowed directly; they are not
    // cloned into the online sumcheck witness.
    let mut outer_poly_refs = outer_owned_polys.iter().collect::<Vec<_>>();
    outer_poly_refs.extend(pp.e_polys.iter());

    let make_term = |b: usize, i: usize| -> Expression<F> {
        let v: Expression<F> =
            Expression::<F>::Polynomial(Query::new(v_start + b, Rotation::cur()));
        let h: Expression<F> =
            Expression::<F>::Polynomial(Query::new(h_start + b * num_parity + i, Rotation::cur()));
        let e: Expression<F> =
            Expression::<F>::Polynomial(Query::new(e_start + i, Rotation::cur()));
        v * h * e
    };

    let mut outer_expression = make_term(0, 0);
    for b in 0..k {
        for i in 0..num_parity {
            if b != 0 || i != 0 {
                outer_expression = outer_expression + make_term(b, i);
            }
        }
    }

    let no_challenges: Vec<F> = Vec::new();
    let no_ys: Vec<Vec<F>> = Vec::new();
    let outer_virtual_poly =
        VirtualPolynomial::new(&outer_expression, outer_poly_refs, &no_challenges, &no_ys);
    let (outer_point, outer_terminal_evals) = Sc::<F>::prove(
        &(),
        num_vars,
        outer_virtual_poly,
        claimed_output_batch,
        &mut NonOneChallengeTranscript(transcript),
    )?;

    if outer_terminal_evals.len() != e_start + num_parity {
        return Err(Error::InvalidSumcheck(
            "wrong Quasar outer terminal vector".to_string(),
        ));
    }

    let e_evals_at_outer_point = outer_terminal_evals[e_start..].to_vec();
    for value in &e_evals_at_outer_point {
        transcript.write_field_element(value)?;
    }

    let mut outer_terminal_eval = F::ZERO;
    for b in 0..k {
        let v_eval = outer_terminal_evals[v_start + b];
        for i in 0..num_parity {
            outer_terminal_eval += v_eval
                * outer_terminal_evals[h_start + b * num_parity + i]
                * outer_terminal_evals[e_start + i];
        }
    }

    let instance_weights_at_outer_point = qabase_gkr_instance_weights(
        &gammas,
        &block_powers,
        &instance_powers,
        &outer_point,
        &e_evals_at_outer_point,
    );

    drop(outer_terminal_evals);
    drop(outer_owned_polys);
    drop(outer_expression);

    // T = C(r) * sum_b kappa_b * v_b(phi(r)).  Restricted outer challenges
    // make this identity available in every execution.  The existing BaseFold
    // batch authenticates each input at the transformed point.
    let (input_multiplier, inner_point) =
        hadamard_mle_change_of_point(&outer_point).ok_or_else(|| {
            Error::InvalidSumcheck("undefined Quasar WHT change of point".to_string())
        })?;
    let inner_terminal_eval = outer_terminal_eval;

    let mut input_evals_at_inner_point = Vec::with_capacity(k);
    let mut combined_input_eval = F::ZERO;
    for b in 0..k {
        let value = eval_poly(
            &endpoint_data.polys[layout.block_poly_index(b, 0)],
            &inner_point,
        );
        transcript.write_field_element(&value)?;
        combined_input_eval += instance_weights_at_outer_point[b] * value;
        input_evals_at_inner_point.push(value);
    }

    if inner_terminal_eval != input_multiplier * combined_input_eval {
        return Err(Error::InvalidSumcheck(
            "Quasar WHT input reduction failed".to_string(),
        ));
    }

    Ok(QABaseTwoLayerGkrProof {
        num_instances: k,
        block_batch_challenge,
        instance_batch_challenge,
        gammas,
        output_evals_at_gammas,
        claimed_output_batch,
        outer_point,
        outer_terminal_eval,
        e_evals_at_outer_point,
        instance_weights_at_outer_point,
        used_wht_change_of_point: true,
        inner_point,
        input_evals_at_inner_point,
        inner_terminal_eval,
    })
}

fn verify_qabase_two_layer_gkr_batch<F, H>(
    vp: &QABaseVerifierParams<F, H>,
    num_instances: usize,
    transcript: &mut impl TranscriptRead<CommitmentChunk<H>, F>,
) -> Result<(bool, QABaseTwoLayerGkrProof<F>), Error>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    type Sc<F> = ClassicSumCheck<EvaluationsProver<F>>;

    let k = num_instances;
    let rho = vp.inverse_rate;
    let num_parity = rho - 1;
    let num_vars = vp.num_vars;

    let block_batch_challenge = transcript.squeeze_challenges(1)[0];
    let instance_batch_challenge = if k > 1 {
        transcript.squeeze_challenges(1)[0]
    } else {
        F::ONE
    };
    let block_powers = powers(block_batch_challenge, num_parity);
    let instance_powers = powers(instance_batch_challenge, k);

    let mut gammas = Vec::with_capacity(k);
    for _ in 0..k {
        let mut per_instance = Vec::with_capacity(num_parity);
        for _ in 0..num_parity {
            per_instance.push(transcript.squeeze_challenges(num_vars));
        }
        gammas.push(per_instance);
    }

    let mut output_evals_at_gammas = Vec::with_capacity(k);
    let mut claimed_output_batch = F::ZERO;
    for b in 0..k {
        let mut per_instance = Vec::with_capacity(num_parity);
        for i in 0..num_parity {
            let value = transcript.read_field_element()?;
            claimed_output_batch += instance_powers[b] * block_powers[i] * value;
            per_instance.push(value);
        }
        output_evals_at_gammas.push(per_instance);
    }

    let (outer_terminal_eval, outer_point) = Sc::<F>::verify(
        &(),
        num_vars,
        3usize,
        claimed_output_batch,
        &mut NonOneChallengeTranscript(transcript),
    )?;

    let mut e_evals_at_outer_point = Vec::with_capacity(num_parity);
    for _ in 0..num_parity {
        e_evals_at_outer_point.push(transcript.read_field_element()?);
    }

    let instance_weights_at_outer_point = qabase_gkr_instance_weights(
        &gammas,
        &block_powers,
        &instance_powers,
        &outer_point,
        &e_evals_at_outer_point,
    );

    let (input_multiplier, inner_point) =
        hadamard_mle_change_of_point(&outer_point).ok_or_else(|| {
            Error::InvalidSumcheck("undefined Quasar WHT change of point".to_string())
        })?;
    let inner_terminal_eval = outer_terminal_eval;

    let mut input_evals_at_inner_point = Vec::with_capacity(k);
    let mut combined_input_eval = F::ZERO;
    for b in 0..k {
        let value = transcript.read_field_element()?;
        combined_input_eval += instance_weights_at_outer_point[b] * value;
        input_evals_at_inner_point.push(value);
    }

    let expected_inner_terminal = input_multiplier * combined_input_eval;
    let ok = inner_terminal_eval == expected_inner_terminal;

    Ok((
        ok,
        QABaseTwoLayerGkrProof {
            num_instances: k,
            block_batch_challenge,
            instance_batch_challenge,
            gammas,
            output_evals_at_gammas,
            claimed_output_batch,
            outer_point,
            outer_terminal_eval,
            e_evals_at_outer_point,
            instance_weights_at_outer_point,
            used_wht_change_of_point: true,
            inner_point,
            input_evals_at_inner_point,
            inner_terminal_eval,
        },
    ))
}

fn collect_two_layer_gkr_claims_prover<F, H>(
    acc: &mut QABaseProverOpeningAccumulator<'_, F, H>,
    layout: &QABaseTwoLayerGkrLayout,
    proof: &QABaseTwoLayerGkrProof<F>,
) where
    F: PcsField,
    H: Hash,
{
    for b in 0..layout.num_instances {
        for i in 0..layout.rho - 1 {
            push_basefold_opening_claim(
                &mut acc.points,
                &mut acc.evals,
                layout.block_poly_index(b, i + 1),
                proof.gammas[b][i].clone(),
                proof.output_evals_at_gammas[b][i],
            );
        }
    }
    for b in 0..layout.num_instances {
        push_basefold_opening_claim(
            &mut acc.points,
            &mut acc.evals,
            layout.block_poly_index(b, 0),
            proof.inner_point.clone(),
            proof.input_evals_at_inner_point[b],
        );
    }
    for i in 0..layout.rho - 1 {
        push_basefold_opening_claim(
            &mut acc.points,
            &mut acc.evals,
            layout.e_poly_index(i),
            proof.outer_point.clone(),
            proof.e_evals_at_outer_point[i],
        );
    }
}

fn collect_two_layer_gkr_claims_verifier<F, H>(
    acc: &mut QABaseVerifierOpeningAccumulator<'_, F, H>,
    layout: &QABaseTwoLayerGkrLayout,
    proof: &QABaseTwoLayerGkrProof<F>,
) where
    F: PcsField,
    H: Hash,
{
    for b in 0..layout.num_instances {
        for i in 0..layout.rho - 1 {
            push_basefold_opening_claim(
                &mut acc.points,
                &mut acc.evals,
                layout.block_poly_index(b, i + 1),
                proof.gammas[b][i].clone(),
                proof.output_evals_at_gammas[b][i],
            );
        }
    }
    for b in 0..layout.num_instances {
        push_basefold_opening_claim(
            &mut acc.points,
            &mut acc.evals,
            layout.block_poly_index(b, 0),
            proof.inner_point.clone(),
            proof.input_evals_at_inner_point[b],
        );
    }
    for i in 0..layout.rho - 1 {
        push_basefold_opening_claim(
            &mut acc.points,
            &mut acc.evals,
            layout.e_poly_index(i),
            proof.outer_point.clone(),
            proof.e_evals_at_outer_point[i],
        );
    }
}

// =============================================================================
// One merged, block-aware sampled-column consistency sumcheck
// =============================================================================

fn qabase_weighted_sum<F: PcsField>(values: &[F], tau: F) -> F {
    let mut acc = F::ZERO;
    let mut power = F::ONE;
    for value in values {
        acc += power * *value;
        power *= tau;
    }
    acc
}

fn selector_block_evals<F: PcsField>(
    rho: usize,
    block_len: usize,
    query_indices: &[usize],
    tau: F,
) -> Vec<Vec<F>> {
    let mut blocks = (0..rho)
        .map(|_| vec![F::ZERO; block_len])
        .collect::<Vec<_>>();
    let mut power = F::ONE;
    for index in query_indices {
        let block = *index / block_len;
        let local = *index % block_len;
        blocks[block][local] += power;
        power *= tau;
    }
    blocks
}

fn selector_block_eval_at_point<F: PcsField>(
    block_index: usize,
    block_len: usize,
    query_indices: &[usize],
    tau: F,
    point: &[F],
) -> F {
    let num_vars = log2_power_of_two(block_len);
    let mut acc = F::ZERO;
    let mut power = F::ONE;
    for index in query_indices {
        let block = *index / block_len;
        let local = *index % block_len;
        if block == block_index {
            acc += power * equality_mle_eval_at_index(local, num_vars, point);
        }
        power *= tau;
    }
    acc
}

#[derive(Clone, Debug)]
pub struct QABaseMergedColumnConsistencyOutput<F: PcsField> {
    pub query_indices: Vec<usize>,
    pub tau: F,
    pub instance_batch_challenge: F,
    pub sc_point: Vec<F>,
    pub proximity_block_evals: Vec<F>,
    pub evaluation_block_evals: Vec<F>,
}

fn prove_merged_column_consistency<F, H>(
    acc: &mut QABaseProverOpeningAccumulator<'_, F, H>,
    pp: &QABaseProverParams<F, H>,
    comm: &QABaseCommitment<F, H, impl QACodewordColumns<F>>,
    endpoint_data: &QABaseEndpointProverData<F, H>,
    layout: &QABaseTwoLayerGkrLayout,
    proximity_weights: &[F],
    evaluation_weights: &[F],
    transcript: &mut impl TranscriptWrite<CommitmentChunk<H>, F>,
    timings: &mut QABaseOpenTimings,
) -> Result<QABaseMergedColumnConsistencyOutput<F>, Error>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    type Sc<F> = ClassicSumCheck<EvaluationsProver<F>>;
    let stage = Instant::now();
    if layout.num_instances != 2 {
        return Err(Error::InvalidPcsOpen(
            "full Quasar opening expects two instances".to_string(),
        ));
    }

    let rho = layout.rho;
    let block_len = 1usize << pp.num_vars;
    let num_cols = rho * block_len;
    let query_challenges = transcript.squeeze_challenges(pp.num_queries);
    let query_indices = query_challenges
        .iter()
        .map(|challenge| field_challenge_to_index(challenge, num_cols))
        .collect::<Vec<_>>();

    let mut proximity_values = Vec::with_capacity(query_indices.len());
    let mut evaluation_values = Vec::with_capacity(query_indices.len());

    let columns = write_column_multiproof::<F,H>(comm, &query_indices, transcript)?;
    for opened_column in columns {
        let (proximity, evaluation) =
            fold_opened_column_pair(&opened_column, proximity_weights, evaluation_weights);
        proximity_values.push(proximity);
        evaluation_values.push(evaluation);
    }

    let tau = transcript.squeeze_challenges(1)[0];
    let instance_batch_challenge = transcript.squeeze_challenges(1)[0];
    let claimed_sum = qabase_weighted_sum(&proximity_values, tau)
        + instance_batch_challenge * qabase_weighted_sum(&evaluation_values, tau);
    timings.column_queries = stage.elapsed();
    let stage = Instant::now();

    let selector_polys = selector_block_evals(rho, block_len, &query_indices, tau)
        .into_iter()
        .map(MultilinearPolynomial::new)
        .collect::<Vec<_>>();

    // Borrow the endpoint polynomials directly.  The old implementation
    // materialized a second cN-sized vector for u + zeta*q.
    let mut poly_refs = Vec::with_capacity(3 * rho);
    for block in 0..rho {
        poly_refs.push(&selector_polys[block]);
        poly_refs.push(&endpoint_data.polys[layout.block_poly_index(0, block)]);
        poly_refs.push(&endpoint_data.polys[layout.block_poly_index(1, block)]);
    }

    let make_term = |block: usize| -> Expression<F> {
        let h: Expression<F> = Expression::<F>::Polynomial(Query::new(3 * block, Rotation::cur()));
        let u: Expression<F> =
            Expression::<F>::Polynomial(Query::new(3 * block + 1, Rotation::cur()));
        let q: Expression<F> =
            Expression::<F>::Polynomial(Query::new(3 * block + 2, Rotation::cur()));
        h * (u + q * instance_batch_challenge)
    };
    let mut expression = make_term(0);
    for block in 1..rho {
        expression = expression + make_term(block);
    }

    let challenges: Vec<F> = Vec::new();
    let ys: Vec<Vec<F>> = Vec::new();
    let virtual_poly = VirtualPolynomial::new(&expression, poly_refs, &challenges, &ys);
    let (sc_point, terminal_evals) =
        Sc::<F>::prove(&(), pp.num_vars, virtual_poly, claimed_sum, transcript)?;
    if terminal_evals.len() != 3 * rho {
        return Err(Error::InvalidSumcheck(
            "wrong merged selector terminal vector".to_string(),
        ));
    }

    let mut proximity_block_evals = Vec::with_capacity(rho);
    let mut evaluation_block_evals = Vec::with_capacity(rho);
    for block in 0..rho {
        // These values are already the sumcheck terminal evaluations; do not
        // evaluate the same endpoint polynomials a second time.
        let u = terminal_evals[3 * block + 1];
        let q = terminal_evals[3 * block + 2];
        transcript.write_field_element(&u)?;
        transcript.write_field_element(&q)?;
        proximity_block_evals.push(u);
        evaluation_block_evals.push(q);

        push_basefold_opening_claim(
            &mut acc.points,
            &mut acc.evals,
            layout.block_poly_index(0, block),
            sc_point.clone(),
            u,
        );
        push_basefold_opening_claim(
            &mut acc.points,
            &mut acc.evals,
            layout.block_poly_index(1, block),
            sc_point.clone(),
            q,
        );
    }

    timings.column_sumcheck = stage.elapsed();
    Ok(QABaseMergedColumnConsistencyOutput {
        query_indices,
        tau,
        instance_batch_challenge,
        sc_point,
        proximity_block_evals,
        evaluation_block_evals,
    })
}

fn verify_merged_column_consistency<F, H>(
    acc: &mut QABaseVerifierOpeningAccumulator<'_, F, H>,
    vp: &QABaseVerifierParams<F, H>,
    comm: &QABaseCommitment<F, H, impl Send + Sync>,
    layout: &QABaseTwoLayerGkrLayout,
    proximity_weights: &[F],
    evaluation_weights: &[F],
    transcript: &mut impl TranscriptRead<CommitmentChunk<H>, F>,
) -> Result<(bool, Option<QABaseMergedColumnConsistencyOutput<F>>), Error>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    type Sc<F> = ClassicSumCheck<EvaluationsProver<F>>;

    let rho = layout.rho;
    let block_len = 1usize << vp.num_vars;
    let num_cols = rho * block_len;
    let root: &Output<H> = comm.as_ref();

    let query_challenges = transcript.squeeze_challenges(vp.num_queries);
    let query_indices = query_challenges
        .iter()
        .map(|challenge| field_challenge_to_index(challenge, num_cols))
        .collect::<Vec<_>>();

    let mut proximity_values = Vec::with_capacity(query_indices.len());
    let mut evaluation_values = Vec::with_capacity(query_indices.len());
    let columns = read_column_multiproof::<F,H>(root, num_cols, vp.num_rows, &query_indices, transcript)?;
    for opened_column in columns {
        let (proximity, evaluation) =
            fold_opened_column_pair(&opened_column, proximity_weights, evaluation_weights);
        proximity_values.push(proximity);
        evaluation_values.push(evaluation);
    }

    let tau = transcript.squeeze_challenges(1)[0];
    let instance_batch_challenge = transcript.squeeze_challenges(1)[0];
    let claimed_sum = qabase_weighted_sum(&proximity_values, tau)
        + instance_batch_challenge * qabase_weighted_sum(&evaluation_values, tau);

    let (terminal_eval, sc_point) =
        Sc::<F>::verify(&(), vp.num_vars, 2usize, claimed_sum, transcript)?;

    let mut proximity_block_evals = Vec::with_capacity(rho);
    let mut evaluation_block_evals = Vec::with_capacity(rho);
    let mut expected_terminal = F::ZERO;
    for block in 0..rho {
        let u = transcript.read_field_element()?;
        let q = transcript.read_field_element()?;
        proximity_block_evals.push(u);
        evaluation_block_evals.push(q);

        let selector_eval =
            selector_block_eval_at_point(block, block_len, &query_indices, tau, &sc_point);
        expected_terminal += selector_eval * (u + instance_batch_challenge * q);

        push_basefold_opening_claim(
            &mut acc.points,
            &mut acc.evals,
            layout.block_poly_index(0, block),
            sc_point.clone(),
            u,
        );
        push_basefold_opening_claim(
            &mut acc.points,
            &mut acc.evals,
            layout.block_poly_index(1, block),
            sc_point.clone(),
            q,
        );
    }

    let ok = terminal_eval == expected_terminal;
    Ok((
        ok,
        Some(QABaseMergedColumnConsistencyOutput {
            query_indices,
            tau,
            instance_batch_challenge,
            sc_point,
            proximity_block_evals,
            evaluation_block_evals,
        }),
    ))
}

// =============================================================================
// DP23 one-endpoint proximity/evaluation merge
// =============================================================================

/// Prove sampled-column consistency for one endpoint whose row weights are the
/// DP23 random linear combination
///
///     combined_weights = proximity_weights + zeta * evaluation_weights.
///
/// Unlike `prove_merged_column_consistency`, this commits and opens only one QA
/// endpoint instance.  The proximity evaluation at the public right point is
/// fixed before `zeta` is sampled, so opening the combined endpoint at
/// `proximity_eval + zeta * claimed_eval` binds the evaluation branch.
fn prove_dp23_column_consistency<F, H>(
    acc: &mut QABaseProverOpeningAccumulator<'_, F, H>,
    pp: &QABaseProverParams<F, H>,
    comm: &QABaseCommitment<F, H, impl QACodewordColumns<F>>,
    endpoint_data: &QABaseEndpointProverData<F, H>,
    layout: &QABaseTwoLayerGkrLayout,
    combined_weights: &[F],
    transcript: &mut impl TranscriptWrite<CommitmentChunk<H>, F>,
    timings: &mut QABaseOpenTimings,
) -> Result<Vec<usize>, Error>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    type Sc<F> = ClassicSumCheck<EvaluationsProver<F>>;
    if layout.num_instances != 1 {
        return Err(Error::InvalidPcsOpen(
            "DP23 merge expects one endpoint instance".to_string(),
        ));
    }

    let query_start = Instant::now();
    let rho = layout.rho;
    let block_len = 1usize << pp.num_vars;
    let num_cols = rho * block_len;
    let query_indices = transcript
        .squeeze_challenges(pp.num_queries)
        .iter()
        .map(|challenge| field_challenge_to_index(challenge, num_cols))
        .collect::<Vec<_>>();

    let mut combined_values = Vec::with_capacity(query_indices.len());
    let multiproof_start = Instant::now();
    let columns = write_column_multiproof::<F,H>(comm, &query_indices, transcript)?;
    timings.column_multiproof = multiproof_start.elapsed();
    for opened_column in columns {
        combined_values.push(inner_product(&opened_column, combined_weights));
    }

    timings.column_queries = query_start.elapsed();
    let sumcheck_start = Instant::now();
    let tau = transcript.squeeze_challenge();
    let claimed_sum = qabase_weighted_sum(&combined_values, tau);
    let selector_polys = selector_block_evals(rho, block_len, &query_indices, tau)
        .into_iter()
        .map(MultilinearPolynomial::new)
        .collect::<Vec<_>>();

    let mut poly_refs = Vec::with_capacity(2 * rho);
    for block in 0..rho {
        poly_refs.push(&selector_polys[block]);
        poly_refs.push(&endpoint_data.polys[layout.block_poly_index(0, block)]);
    }
    let make_term = |block: usize| -> Expression<F> {
        let selector = Expression::<F>::Polynomial(Query::new(2 * block, Rotation::cur()));
        let endpoint = Expression::<F>::Polynomial(Query::new(2 * block + 1, Rotation::cur()));
        selector * endpoint
    };
    let mut expression = make_term(0);
    for block in 1..rho {
        expression = expression + make_term(block);
    }
    let no_challenges = Vec::new();
    let no_ys = Vec::new();
    let virtual_poly = VirtualPolynomial::new(&expression, poly_refs, &no_challenges, &no_ys);
    let (sc_point, terminal_evals) =
        Sc::<F>::prove(&(), pp.num_vars, virtual_poly, claimed_sum, transcript)?;
    if terminal_evals.len() != 2 * rho {
        return Err(Error::InvalidSumcheck(
            "wrong DP23 selector terminal vector".to_string(),
        ));
    }

    for block in 0..rho {
        let value = terminal_evals[2 * block + 1];
        transcript.write_field_element(&value)?;
        push_basefold_opening_claim(
            &mut acc.points,
            &mut acc.evals,
            layout.block_poly_index(0, block),
            sc_point.clone(),
            value,
        );
    }
    timings.column_sumcheck = sumcheck_start.elapsed();
    Ok(query_indices)
}

fn verify_dp23_column_consistency<F, H>(
    acc: &mut QABaseVerifierOpeningAccumulator<'_, F, H>,
    vp: &QABaseVerifierParams<F, H>,
    comm: &QABaseCommitment<F, H, impl Send + Sync>,
    layout: &QABaseTwoLayerGkrLayout,
    combined_weights: &[F],
    transcript: &mut impl TranscriptRead<CommitmentChunk<H>, F>,
) -> Result<(bool, Vec<usize>), Error>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    type Sc<F> = ClassicSumCheck<EvaluationsProver<F>>;
    if layout.num_instances != 1 {
        return Err(Error::InvalidPcsOpen(
            "DP23 merge expects one verifier endpoint".to_string(),
        ));
    }

    let rho = layout.rho;
    let block_len = 1usize << vp.num_vars;
    let num_cols = rho * block_len;
    let query_indices = transcript
        .squeeze_challenges(vp.num_queries)
        .iter()
        .map(|challenge| field_challenge_to_index(challenge, num_cols))
        .collect::<Vec<_>>();
    let root: &Output<H> = comm.as_ref();
    let mut combined_values = Vec::with_capacity(query_indices.len());
    let columns = read_column_multiproof::<F,H>(root, num_cols, vp.num_rows, &query_indices, transcript)?;
    for opened_column in columns {
        combined_values.push(inner_product(&opened_column, combined_weights));
    }

    let tau = transcript.squeeze_challenge();
    let claimed_sum = qabase_weighted_sum(&combined_values, tau);
    let (terminal_eval, sc_point) = Sc::<F>::verify(&(), vp.num_vars, 2, claimed_sum, transcript)?;
    let mut expected_terminal = F::ZERO;
    for block in 0..rho {
        let value = transcript.read_field_element()?;
        let selector_eval =
            selector_block_eval_at_point(block, block_len, &query_indices, tau, &sc_point);
        expected_terminal += selector_eval * value;
        push_basefold_opening_claim(
            &mut acc.points,
            &mut acc.evals,
            layout.block_poly_index(0, block),
            sc_point.clone(),
            value,
        );
    }
    Ok((terminal_eval == expected_terminal, query_indices))
}

/// Wall-clock stages of a Quasar opening; all fields are disjoint.
/// Sumcheck stages include their witness/selector preparation and terminal claims.
/// BaseFold's internal batching sumcheck belongs to `basefold_open`.
#[derive(Clone, Debug, Default)]
pub struct QABaseOpenTimings {
    pub row_combine: Duration,
    pub endpoint_encode: Duration,
    pub basefold_commit: Duration,
    pub gkr_sumcheck: Duration,
    pub column_queries: Duration,
    /// Nested in column_queries. Includes gathering and writing opened values.
    pub column_multiproof: Duration,
    pub column_sumcheck: Duration,
    pub claim_prepare: Duration,
    pub basefold_open: Duration,
}

/// Full Quasar opening with the DP23 proximity/evaluation merge.
///
/// The prover first fixes `a = (r^T M)(z_right)`, then the transcript samples
/// `zeta`.  Only the combined endpoint
///
///     (r + zeta * eq(z_left, .))^T M
///
/// is QA-encoded and committed.  Its opening at `z_right` is constrained to
/// `a + zeta * claimed_value`.  Thus rate-half QA uses two online BaseFold
/// commitments instead of four in the two-endpoint path.
pub fn prove_qabase_open_dp23_merged<F, H>(
    pp: &QABaseProverParams<F, H>,
    word: &(impl QACodewordRows<F> + ?Sized),
    comm: &QABaseCommitment<F, H, impl QACodewordColumns<F>>,
    z_left: Vec<F>,
    z_right: Vec<F>,
    claimed_value: F,
    transcript: &mut impl TranscriptWrite<CommitmentChunk<H>, F>,
) -> Result<QABaseFullOpenTwoLayerGkrProverOutput, Error>
where
    F: PcsField + Serialize + DeserializeOwned + Send + Sync,
    H: Hash,
{
    prove_qabase_open_dp23_merged_profiled(
        pp,
        word,
        comm,
        z_left,
        z_right,
        claimed_value,
        transcript,
    )
    .map(|(output, _)| output)
}

/// Same DP23 proof and transcript, with disjoint wall-clock stage measurements.
pub fn prove_qabase_open_dp23_merged_profiled<F, H>(
    pp: &QABaseProverParams<F, H>,
    word: &(impl QACodewordRows<F> + ?Sized),
    comm: &QABaseCommitment<F, H, impl QACodewordColumns<F>>,
    z_left: Vec<F>,
    z_right: Vec<F>,
    claimed_value: F,
    transcript: &mut impl TranscriptWrite<CommitmentChunk<H>, F>,
) -> Result<(QABaseFullOpenTwoLayerGkrProverOutput, QABaseOpenTimings), Error>
where
    F: PcsField + Serialize + DeserializeOwned + Send + Sync,
    H: Hash,
{
    prove_qabase_open_dp23_profiled_with_endpoint_backend(
        pp, word, comm, z_left, z_right, claimed_value, transcript, None,
    )
}

/// Run the same DP23 proof with a backend scoped to endpoint encoding and commitment.
pub fn prove_qabase_open_dp23_profiled_with_endpoint_backend<F, H>(
    pp: &QABaseProverParams<F, H>,
    word: &(impl QACodewordRows<F> + ?Sized),
    comm: &QABaseCommitment<F, H, impl QACodewordColumns<F>>,
    z_left: Vec<F>,
    z_right: Vec<F>,
    claimed_value: F,
    transcript: &mut impl TranscriptWrite<CommitmentChunk<H>, F>,
    endpoint_backend: Option<Arc<dyn super::quasar_gpu::ProverBackend>>,
) -> Result<(QABaseFullOpenTwoLayerGkrProverOutput, QABaseOpenTimings), Error>
where
    F: PcsField + Serialize + DeserializeOwned + Send + Sync,
    H: Hash,
{
    let mut timings = QABaseOpenTimings::default();
    let row_start = Instant::now();
    type Pcs<F, H> = Basefold<F, H, QABaseFoldConfig>;
    if word.num_rows() != pp.num_rows
        || word.num_cols() != (1usize << pp.num_vars)
        || z_left.len() != log2_power_of_two(pp.num_rows)
        || z_right.len() != pp.num_vars
    {
        return Err(Error::InvalidPcsParam(
            "invalid DP23 Quasar opening dimensions".to_string(),
        ));
    }

    let row_challenges = transcript.squeeze_challenges(pp.num_rows);
    let row_weights = qabase_row_weights_from_z_left(pp.num_rows, &z_left);
    let (proximity_input, evaluation_input) =
        linear_combine_rows_pair_parallel(word, &row_challenges, &row_weights)?;

    let proximity_eval = eval_mle_from_evals(&proximity_input, &z_right);
    transcript.write_field_element(&proximity_eval)?;
    let zeta = transcript.squeeze_challenge();
    let combined_weights = row_challenges
        .iter()
        .zip(&row_weights)
        .map(|(proximity, evaluation)| *proximity + zeta * *evaluation)
        .collect::<Vec<_>>();
    let combined_input = proximity_input
        .into_par_iter()
        .zip(evaluation_input.into_par_iter())
        .map(|(proximity, evaluation)| proximity + zeta * evaluation)
        .collect::<Vec<_>>();

    timings.row_combine = row_start.elapsed();
    let commit_endpoint = || commit_endpoint_instances_with_basefold_profiled(pp, vec![combined_input], transcript);
    let (mut endpoint_data, encode_time, commit_time) = match endpoint_backend {
        Some(backend) => super::quasar_gpu::with_backend(backend, commit_endpoint)??,
        None => commit_endpoint()?,
    };
    timings.endpoint_encode = encode_time;
    timings.basefold_commit = commit_time;
    let gkr_start = Instant::now();
    let endpoint_commitment_count = endpoint_data.commitments.block_commitments.len();
    let layout = QABaseTwoLayerGkrLayout {
        rho: pp.inverse_rate,
        num_instances: 1,
        block_starts: vec![0],
        e_start: pp.inverse_rate,
    };
    let gkr = prove_qabase_two_layer_gkr_batch(pp, &mut endpoint_data, &layout, transcript)?;
    timings.gkr_sumcheck = gkr_start.elapsed();
    let claim_start = Instant::now();
    let (mut opening_acc, accumulator_layout) =
        build_two_layer_gkr_prover_accumulator(&endpoint_data, pp);
    collect_two_layer_gkr_claims_prover(&mut opening_acc, &accumulator_layout, &gkr);

    timings.claim_prepare = claim_start.elapsed();
    let query_indices = prove_dp23_column_consistency(
        &mut opening_acc,
        pp,
        comm,
        &endpoint_data,
        &layout,
        &combined_weights,
        transcript,
        &mut timings,
    )?;

    let claim_start = Instant::now();
    let combined_eval = proximity_eval + zeta * claimed_value;
    let actual_combined_eval = eval_poly(
        &endpoint_data.polys[layout.block_poly_index(0, 0)],
        &z_right,
    );
    if actual_combined_eval != combined_eval {
        return Err(Error::InvalidPcsOpen(
            "DP23 merged evaluation consistency failure".to_string(),
        ));
    }
    push_basefold_opening_claim(
        &mut opening_acc.points,
        &mut opening_acc.evals,
        layout.block_poly_index(0, 0),
        z_right,
        combined_eval,
    );

    let opening_claim_count = opening_acc.evals.len();
    let unique_opening_point_count = opening_acc.points.len();
    timings.claim_prepare += claim_start.elapsed();
    let open_start = Instant::now();
    Pcs::<F, H>::batch_open(
        &pp.basefold_prover_param,
        opening_acc.polys.iter().copied(),
        opening_acc.comms.iter().copied(),
        &opening_acc.points,
        &opening_acc.evals,
        transcript,
    )?;

    timings.basefold_open = open_start.elapsed();

    Ok((
        QABaseFullOpenTwoLayerGkrProverOutput {
            endpoint_commitment_count,
            opening_claim_count,
            unique_opening_point_count,
            query_indices,
            ok_eval_value: true,
        },
        timings,
    ))
}

pub fn verify_qabase_open_dp23_merged<F, H>(
    vp: &QABaseVerifierParams<F, H>,
    comm: &QABaseCommitment<F, H, impl Send + Sync>,
    z_left: Vec<F>,
    z_right: Vec<F>,
    claimed_value: F,
    transcript: &mut impl TranscriptRead<CommitmentChunk<H>, F>,
) -> Result<(bool, QABaseFullOpenTwoLayerGkrVerifierOutput), Error>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    type Pcs<F, H> = Basefold<F, H, QABaseFoldConfig>;
    if z_left.len() != log2_power_of_two(vp.num_rows) || z_right.len() != vp.num_vars {
        return Err(Error::InvalidPcsParam(
            "invalid DP23 Quasar verifier dimensions".to_string(),
        ));
    }
    let root_from_transcript = transcript.read_commitment()?;
    let committed_root: &Output<H> = comm.as_ref();
    if &root_from_transcript != committed_root {
        return Ok((false, QABaseFullOpenTwoLayerGkrVerifierOutput::rejected()));
    }

    let row_challenges = transcript.squeeze_challenges(vp.num_rows);
    let row_weights = qabase_row_weights_from_z_left(vp.num_rows, &z_left);
    let proximity_eval = transcript.read_field_element()?;
    let zeta = transcript.squeeze_challenge();
    let combined_weights = row_challenges
        .iter()
        .zip(&row_weights)
        .map(|(proximity, evaluation)| *proximity + zeta * *evaluation)
        .collect::<Vec<_>>();

    let endpoint_commitments = read_endpoint_block_commitments(vp, 1, transcript)?;
    let endpoint_commitment_count = endpoint_commitments.block_commitments.len();
    let (mut opening_acc, layout) =
        build_two_layer_gkr_verifier_accumulator(&endpoint_commitments, vp);
    let (ok_gkr, gkr) = verify_qabase_two_layer_gkr_batch(vp, 1, transcript)?;
    if !ok_gkr {
        return Ok((false, QABaseFullOpenTwoLayerGkrVerifierOutput::rejected()));
    }
    collect_two_layer_gkr_claims_verifier(&mut opening_acc, &layout, &gkr);

    let (ok_columns, query_indices) = verify_dp23_column_consistency(
        &mut opening_acc,
        vp,
        comm,
        &layout,
        &combined_weights,
        transcript,
    )?;
    if !ok_columns {
        return Ok((false, QABaseFullOpenTwoLayerGkrVerifierOutput::rejected()));
    }

    push_basefold_opening_claim(
        &mut opening_acc.points,
        &mut opening_acc.evals,
        layout.block_poly_index(0, 0),
        z_right,
        proximity_eval + zeta * claimed_value,
    );
    let opening_claim_count = opening_acc.evals.len();
    let unique_opening_point_count = opening_acc.points.len();
    Pcs::<F, H>::batch_verify(
        &vp.basefold_verifier_param,
        opening_acc.comms.iter().copied(),
        &opening_acc.points,
        &opening_acc.evals,
        transcript,
    )?;

    Ok((
        true,
        QABaseFullOpenTwoLayerGkrVerifierOutput {
            endpoint_commitment_count,
            opening_claim_count,
            unique_opening_point_count,
            query_indices,
        },
    ))
}

// =============================================================================
// Full opening
// =============================================================================

#[derive(Clone, Debug)]
pub struct QABaseFullOpenTwoLayerGkrProverOutput {
    pub endpoint_commitment_count: usize,
    pub opening_claim_count: usize,
    pub unique_opening_point_count: usize,
    pub query_indices: Vec<usize>,
    pub ok_eval_value: bool,
}

#[derive(Clone, Debug)]
pub struct QABaseFullOpenTwoLayerGkrVerifierOutput {
    pub endpoint_commitment_count: usize,
    pub opening_claim_count: usize,
    pub unique_opening_point_count: usize,
    pub query_indices: Vec<usize>,
}

impl QABaseFullOpenTwoLayerGkrVerifierOutput {
    fn rejected() -> Self {
        Self {
            endpoint_commitment_count: 0,
            opening_claim_count: 0,
            unique_opening_point_count: 0,
            query_indices: Vec::new(),
        }
    }
}

pub fn prove_qabase_open_full_two_layer_gkr<F, H>(
    pp: &QABaseProverParams<F, H>,
    word: &(impl QACodewordRows<F> + ?Sized),
    comm: &QABaseCommitment<F, H, impl QACodewordColumns<F>>,
    z_left: Vec<F>,
    z_right: Vec<F>,
    claimed_value: F,
    transcript: &mut impl TranscriptWrite<CommitmentChunk<H>, F>,
) -> Result<QABaseFullOpenTwoLayerGkrProverOutput, Error>
where
    F: PcsField + Serialize + DeserializeOwned + Send + Sync,
    H: Hash,
{
    type Pcs<F, H> = Basefold<F, H, QABaseFoldConfig>;
    let now = Instant::now();
    let mut timings = QABaseOpenTimings::default();

    if word.num_rows() != pp.num_rows
        || word.num_cols() != (1usize << pp.num_vars)
        || (0..word.num_rows()).any(|i| word.row(i).len() != word.num_cols())
        || z_left.len() != log2_power_of_two(pp.num_rows)
        || z_right.len() != pp.num_vars
    {
        return Err(Error::InvalidPcsParam(
            "invalid Quasar full-opening dimensions".to_string(),
        ));
    }

    let stage = Instant::now();
    let row_challenges = transcript.squeeze_challenges(pp.num_rows);
    let row_weights = qabase_row_weights_from_z_left(pp.num_rows, &z_left);

    let (proximity_input, evaluation_input) =
        linear_combine_rows_pair_parallel(word, &row_challenges, &row_weights)?;
    timings.row_combine = stage.elapsed();

    let (mut endpoint_data, encode_time, commit_time) = commit_endpoint_instances_with_basefold_profiled(
        pp,
        vec![proximity_input, evaluation_input],
        transcript,
    )?;
    timings.endpoint_encode = encode_time;
    timings.basefold_commit = commit_time;
    let endpoint_commitment_count = endpoint_data.commitments.block_commitments.len();

    // Run GKR before constructing the borrowed BaseFold accumulator, because
    // GKR moves `middle_evals` out of endpoint_data to release that memory.
    let stage = Instant::now();
    let gkr_layout = QABaseTwoLayerGkrLayout {
        rho: pp.inverse_rate,
        num_instances: endpoint_data.commitments.num_instances,
        block_starts: (0..endpoint_data.commitments.num_instances)
            .map(|b| b * pp.inverse_rate)
            .collect(),
        e_start: endpoint_data.commitments.num_instances * pp.inverse_rate,
    };
    let gkr = prove_qabase_two_layer_gkr_batch(pp, &mut endpoint_data, &gkr_layout, transcript)?;
    timings.gkr_sumcheck = stage.elapsed();

    let stage = Instant::now();
    let (mut opening_acc, layout) = build_two_layer_gkr_prover_accumulator(&endpoint_data, pp);
    collect_two_layer_gkr_claims_prover(&mut opening_acc, &layout, &gkr);
    timings.claim_prepare = stage.elapsed();

    let column_consistency = prove_merged_column_consistency(
        &mut opening_acc,
        pp,
        comm,
        &endpoint_data,
        &layout,
        &row_challenges,
        &row_weights,
        transcript,
        &mut timings,
    )?;

    let stage = Instant::now();
    let actual_value = eval_poly(
        &endpoint_data.polys[layout.block_poly_index(1, 0)],
        &z_right,
    );
    if actual_value != claimed_value {
        return Err(Error::InvalidPcsOpen(
            "claimed Quasar evaluation does not match the witness".to_string(),
        ));
    }
    push_basefold_opening_claim(
        &mut opening_acc.points,
        &mut opening_acc.evals,
        layout.block_poly_index(1, 0),
        z_right,
        claimed_value,
    );

    let opening_claim_count = opening_acc.evals.len();
    let unique_opening_point_count = opening_acc.points.len();
    timings.claim_prepare += stage.elapsed();

    // `middle_evals` have already been moved and released by GKR.  The full
    // endpoint witness is not returned, so only the BaseFold prover state stays
    // live for the final opening.
    let stage = Instant::now();
    Pcs::<F, H>::batch_open(
        &pp.basefold_prover_param,
        opening_acc.polys.iter().copied(),
        opening_acc.comms.iter().copied(),
        &opening_acc.points,
        &opening_acc.evals,
        transcript,
    )?;
    timings.basefold_open = stage.elapsed();
    if std::env::var_os("QUASAR_PROFILE_OPEN").is_some() {
        println!("Quasar open profile {:?}", timings);
    }

    println!(
        "Quasar two-layer GKR prove {:?}, endpoints {}, claims {}, unique points {}",
        now.elapsed(),
        endpoint_commitment_count,
        opening_claim_count,
        unique_opening_point_count,
    );

    Ok(QABaseFullOpenTwoLayerGkrProverOutput {
        endpoint_commitment_count,
        opening_claim_count,
        unique_opening_point_count,
        query_indices: column_consistency.query_indices,
        ok_eval_value: true,
    })
}

pub fn verify_qabase_open_full_two_layer_gkr<F, H>(
    vp: &QABaseVerifierParams<F, H>,
    comm: &QABaseCommitment<F, H, impl Send + Sync>,
    z_left: Vec<F>,
    z_right: Vec<F>,
    claimed_value: F,
    transcript: &mut impl TranscriptRead<CommitmentChunk<H>, F>,
) -> Result<(bool, QABaseFullOpenTwoLayerGkrVerifierOutput), Error>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    type Pcs<F, H> = Basefold<F, H, QABaseFoldConfig>;
    let now = Instant::now();

    if z_left.len() != log2_power_of_two(vp.num_rows) || z_right.len() != vp.num_vars {
        return Err(Error::InvalidPcsParam(
            "invalid Quasar evaluation point dimensions".to_string(),
        ));
    }

    let root_from_transcript = transcript.read_commitment()?;
    let committed_root: &Output<H> = comm.as_ref();
    if &root_from_transcript != committed_root {
        return Ok((false, QABaseFullOpenTwoLayerGkrVerifierOutput::rejected()));
    }

    let row_challenges = transcript.squeeze_challenges(vp.num_rows);
    let row_weights = qabase_row_weights_from_z_left(vp.num_rows, &z_left);

    let endpoint_commitments = read_endpoint_block_commitments(vp, 2, transcript)?;
    let endpoint_commitment_count = endpoint_commitments.block_commitments.len();
    let (mut opening_acc, layout) =
        build_two_layer_gkr_verifier_accumulator(&endpoint_commitments, vp);

    let (ok_gkr, gkr) = verify_qabase_two_layer_gkr_batch(vp, 2, transcript)?;
    if !ok_gkr {
        return Ok((false, QABaseFullOpenTwoLayerGkrVerifierOutput::rejected()));
    }
    collect_two_layer_gkr_claims_verifier(&mut opening_acc, &layout, &gkr);

    let (ok_columns, column_consistency) = verify_merged_column_consistency(
        &mut opening_acc,
        vp,
        comm,
        &layout,
        &row_challenges,
        &row_weights,
        transcript,
    )?;
    let Some(column_consistency) = column_consistency else {
        return Ok((false, QABaseFullOpenTwoLayerGkrVerifierOutput::rejected()));
    };
    if !ok_columns {
        return Ok((false, QABaseFullOpenTwoLayerGkrVerifierOutput::rejected()));
    }

    push_basefold_opening_claim(
        &mut opening_acc.points,
        &mut opening_acc.evals,
        layout.block_poly_index(1, 0),
        z_right,
        claimed_value,
    );

    let opening_claim_count = opening_acc.evals.len();
    let unique_opening_point_count = opening_acc.points.len();
    Pcs::<F, H>::batch_verify(
        &vp.basefold_verifier_param,
        opening_acc.comms.iter().copied(),
        &opening_acc.points,
        &opening_acc.evals,
        transcript,
    )?;

    println!(
        "Quasar two-layer GKR verify {:?}, endpoints {}, claims {}, unique points {}",
        now.elapsed(),
        endpoint_commitment_count,
        opening_claim_count,
        unique_opening_point_count,
    );

    Ok((
        true,
        QABaseFullOpenTwoLayerGkrVerifierOutput {
            endpoint_commitment_count,
            opening_claim_count,
            unique_opening_point_count,
            query_indices: column_consistency.query_indices,
        },
    ))
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod test {
    use super::*;
    use crate::util::{
        hash::Blake2s,
        new_fields::Mersenne127,
        transcript::{
            Blake2sTranscript, FieldTranscript, FieldTranscriptRead, FieldTranscriptWrite,
            InMemoryTranscript, Transcript, TranscriptWrite,
        },
    };
    use halo2_curves::bn256::Fr;
    use rand_chacha::{rand_core::SeedableRng, ChaCha8Rng};
    use std::io::Cursor;

    type TestTranscript = Blake2sTranscript<Cursor<Vec<u8>>>;

    fn random_matrix(rows: usize, cols: usize, rng: &mut ChaCha8Rng) -> Vec<Vec<Fr>> {
        (0..rows)
            .map(|_| (0..cols).map(|_| Fr::random(&mut *rng)).collect())
            .collect()
    }

    fn check_hadamard_change_of_point_identity<F: PcsField>() {
        let mut rng = ChaCha8Rng::from_seed([103u8; 32]);
        let half = F::from(2u64).invert().unwrap();
        for num_vars in 0..=7 {
            let input = (0..1usize << num_vars)
                .map(|_| F::random(&mut rng))
                .collect::<Vec<_>>();
            let mut transformed = input.clone();
            wht(&mut transformed);
            for sample in 0..3 {
                let mut point = (0..num_vars)
                    .map(|_| loop {
                        let value = F::random(&mut rng);
                        if value != F::ONE {
                            break value;
                        }
                    })
                    .collect::<Vec<_>>();
                if sample == 1 {
                    point.fill(F::ZERO);
                } else if sample == 2 {
                    point.fill(half);
                }
                let (scale, input_point) = hadamard_mle_change_of_point(&point).unwrap();
                assert_eq!(
                    eval_mle_from_evals(&transformed, &point),
                    scale * eval_mle_from_evals(&input, &input_point),
                );

                // Check every coefficient of the linear functional as well
                // as the identity for the randomly chosen input vector.
                let weights = hadamard_tensor_mle_evals_on_hypercube(&point);
                for (index, weight) in weights.into_iter().enumerate() {
                    assert_eq!(
                        weight,
                        scale * equality_mle_eval_at_index(index, num_vars, &input_point),
                    );
                }
                for coordinate in 0..num_vars {
                    let mut singular_point = point.clone();
                    singular_point[coordinate] = F::ONE;
                    assert!(hadamard_mle_change_of_point(&singular_point).is_none());
                }
            }
        }
    }

    #[test]
    fn test_hadamard_change_of_point_identity() {
        check_hadamard_change_of_point_identity::<Fr>();
        check_hadamard_change_of_point_identity::<Mersenne127>();
    }

    /// Test-only transcript that forces consecutive challenge draws.  Both
    /// parties still advance the underlying transcript in exactly the same
    /// way, so the remaining challenges and final BaseFold proof are tested.
    struct ForcedChallengeTranscript<'a> {
        inner: &'a mut TestTranscript,
        challenge_index: usize,
        forced_index: usize,
        forced_count: usize,
        forced_value: Fr,
    }

    impl FieldTranscript<Fr> for ForcedChallengeTranscript<'_> {
        fn squeeze_challenge(&mut self) -> Fr {
            let sampled = self.inner.squeeze_challenge();
            let value = if (self.forced_index..self.forced_index + self.forced_count)
                .contains(&self.challenge_index)
            {
                self.forced_value
            } else {
                sampled
            };
            self.challenge_index += 1;
            value
        }

        fn common_field_element(&mut self, value: &Fr) -> Result<(), Error> {
            self.inner.common_field_element(value)
        }
    }

    impl FieldTranscriptWrite<Fr> for ForcedChallengeTranscript<'_> {
        fn write_field_element(&mut self, value: &Fr) -> Result<(), Error> {
            self.inner.write_field_element(value)
        }
    }

    impl FieldTranscriptRead<Fr> for ForcedChallengeTranscript<'_> {
        fn read_field_element(&mut self) -> Result<Fr, Error> {
            self.inner.read_field_element()
        }
    }

    impl Transcript<Output<Blake2s>, Fr> for ForcedChallengeTranscript<'_> {
        fn common_commitment(&mut self, comm: &Output<Blake2s>) -> Result<(), Error> {
            <TestTranscript as Transcript<Output<Blake2s>, Fr>>::common_commitment(self.inner, comm)
        }
    }

    impl TranscriptWrite<Output<Blake2s>, Fr> for ForcedChallengeTranscript<'_> {
        fn write_commitment(&mut self, comm: &Output<Blake2s>) -> Result<(), Error> {
            <TestTranscript as TranscriptWrite<Output<Blake2s>, Fr>>::write_commitment(
                self.inner, comm,
            )
        }
    }

    impl TranscriptRead<Output<Blake2s>, Fr> for ForcedChallengeTranscript<'_> {
        fn read_commitment(&mut self) -> Result<Output<Blake2s>, Error> {
            <TestTranscript as TranscriptRead<Output<Blake2s>, Fr>>::read_commitment(self.inner)
        }
    }

    #[test]
    fn test_non_one_challenge_sampling() {
        let mut inner = TestTranscript::new(());
        let mut transcript = ForcedChallengeTranscript {
            inner: &mut inner,
            challenge_index: 0,
            forced_index: 0,
            forced_count: 3,
            forced_value: Fr::ONE,
        };
        let challenges = NonOneChallengeTranscript(&mut transcript).squeeze_challenges(4);
        assert!(challenges.iter().all(|challenge| *challenge != Fr::ONE));
        assert_eq!(transcript.challenge_index, 7);

        // Outside the first-sumcheck adapter a draw of one stays valid.
        transcript.forced_index = transcript.challenge_index;
        assert_eq!(transcript.squeeze_challenge(), Fr::ONE);
    }

    fn check_gkr_wht_reduction(
        inverse_rate: usize,
        num_instances: usize,
        forced_outer_value: Fr,
        zero_coefficients: bool,
    ) {
        type Pcs = Basefold<Fr, Blake2s, QABaseFoldConfig>;
        let num_vars = 4;
        let poly_size = 1usize << num_vars;
        let num_parity = inverse_rate - 1;
        let mut rng = ChaCha8Rng::from_seed([107u8; 32]);
        let mut param =
            setup::<Fr, Blake2s>(poly_size, 1, &mut rng, Some(4), Some(inverse_rate), Some(4));
        if zero_coefficients {
            // Exercise kappa = 0 without dividing by the instance weights.
            for coefficients in &mut param.qa_params.e {
                coefficients.fill(Fr::ZERO);
            }
        }
        let (pp, vp) = trim::<Fr, Blake2s>(&param, poly_size, 1);
        let inputs = random_matrix(num_instances, poly_size, &mut rng);
        // This focused test supplies endpoint commitments as public inputs;
        // the end-to-end tests below also exercise their transcript encoding.
        let mut commitment_transcript = TestTranscript::new(());
        let mut endpoints =
            commit_endpoint_instances_with_basefold(&pp, inputs, &mut commitment_transcript)
                .unwrap();
        let layout = QABaseTwoLayerGkrLayout {
            rho: inverse_rate,
            num_instances,
            block_starts: (0..num_instances).map(|b| b * inverse_rate).collect(),
            e_start: num_instances * inverse_rate,
        };
        let header_challenges =
            1 + usize::from(num_instances > 1) + num_instances * num_parity * num_vars;
        // Force draws for the last outer coordinate, including repeated ones
        // that must be rejected before the transformed input point is built.
        let forced_index = header_challenges + num_vars - 1;
        let rejected_draws = if forced_outer_value == Fr::ONE { 3 } else { 0 };
        let forced_count = rejected_draws.max(1);
        let expected_challenges = header_challenges + num_vars + rejected_draws;
        let mut prover_transcript = TestTranscript::new(());
        let gkr = {
            let mut transcript = ForcedChallengeTranscript {
                inner: &mut prover_transcript,
                challenge_index: 0,
                forced_index,
                forced_count,
                forced_value: forced_outer_value,
            };
            let gkr =
                prove_qabase_two_layer_gkr_batch(&pp, &mut endpoints, &layout, &mut transcript)
                    .unwrap();
            assert_eq!(transcript.challenge_index, expected_challenges);
            gkr
        };
        assert!(gkr.used_wht_change_of_point);
        assert!(gkr
            .outer_point
            .iter()
            .all(|coordinate| *coordinate != Fr::ONE));
        if rejected_draws == 0 {
            assert_eq!(gkr.outer_point[num_vars - 1], forced_outer_value);
        }
        let (scale, mapped) = hadamard_mle_change_of_point(&gkr.outer_point).unwrap();
        assert_eq!(gkr.inner_point, mapped);
        assert_eq!(
            gkr.outer_terminal_eval,
            scale
                * inner_product(
                    &gkr.instance_weights_at_outer_point,
                    &gkr.input_evals_at_inner_point,
                ),
        );
        if zero_coefficients {
            assert!(gkr
                .instance_weights_at_outer_point
                .iter()
                .all(|weight| *weight == Fr::ZERO));
        }
        let (mut acc, layout) = build_two_layer_gkr_prover_accumulator(&endpoints, &pp);
        collect_two_layer_gkr_claims_prover(&mut acc, &layout, &gkr);
        // The change of point preserves all output, coefficient, and input
        // claims.  Only the second sumcheck's messages disappear.
        assert_eq!(acc.evals.len(), num_instances * inverse_rate + num_parity);
        Pcs::batch_open(
            &pp.basefold_prover_param,
            acc.polys.iter().copied(),
            acc.comms.iter().copied(),
            &acc.points,
            &acc.evals,
            &mut prover_transcript,
        )
        .unwrap();
        let proof = prover_transcript.into_proof();
        let mut verifier_transcript = TestTranscript::from_proof((), &proof);
        let (ok, verifier_gkr) = {
            let mut transcript = ForcedChallengeTranscript {
                inner: &mut verifier_transcript,
                challenge_index: 0,
                forced_index,
                forced_count,
                forced_value: forced_outer_value,
            };
            let result =
                verify_qabase_two_layer_gkr_batch(&vp, num_instances, &mut transcript).unwrap();
            assert_eq!(transcript.challenge_index, expected_challenges);
            result
        };
        assert!(ok);
        assert!(verifier_gkr.used_wht_change_of_point);
        assert_eq!(verifier_gkr.outer_point, gkr.outer_point);
        assert_eq!(verifier_gkr.inner_point, gkr.inner_point);
        let (mut acc, layout) =
            build_two_layer_gkr_verifier_accumulator(&endpoints.commitments, &vp);
        collect_two_layer_gkr_claims_verifier(&mut acc, &layout, &verifier_gkr);
        Pcs::batch_verify(
            &vp.basefold_verifier_param,
            acc.comms.iter().copied(),
            &acc.points,
            &acc.evals,
            &mut verifier_transcript,
        )
        .unwrap();

        if !zero_coefficients {
            // The last GKR field element is the last input evaluation.  Its
            // alteration must fail the terminal check before BaseFold.
            let gkr_fields = num_instances * num_parity + 4 * num_vars + num_parity + num_instances;
            let mut altered_proof = proof;
            let mut altered_eval =
                (gkr.input_evals_at_inner_point[num_instances - 1] + Fr::ONE).to_repr();
            altered_eval.as_mut().reverse();
            let field_bytes = altered_eval.as_ref().len();
            altered_proof[(gkr_fields - 1) * field_bytes..gkr_fields * field_bytes]
                .copy_from_slice(altered_eval.as_ref());
            let mut verifier_transcript = TestTranscript::from_proof((), &altered_proof);
            let mut transcript = ForcedChallengeTranscript {
                inner: &mut verifier_transcript,
                challenge_index: 0,
                forced_index,
                forced_count,
                forced_value: forced_outer_value,
            };
            let (ok, _) =
                verify_qabase_two_layer_gkr_batch(&vp, num_instances, &mut transcript).unwrap();
            assert!(!ok);
        }
    }

    #[test]
    fn test_gkr_wht_change_of_point_and_rejection_sampling() {
        let half = Fr::from(2u64).invert().unwrap();
        for inverse_rate in [2, 4] {
            for num_instances in [1, 2] {
                for forced_value in [half, Fr::ONE] {
                    check_gkr_wht_reduction(inverse_rate, num_instances, forced_value, false);
                }
            }
        }
    }

    #[test]
    fn test_gkr_wht_reduction_zero_weights() {
        for forced_value in [Fr::ZERO, Fr::ONE] {
            check_gkr_wht_reduction(4, 2, forced_value, true);
        }
    }

    #[test]
    fn test_commit_rate_2_and_4() {
        for inverse_rate in [2usize, 4usize] {
            let poly_size = 1usize << 6;
            let num_rows = 4;
            let mut rng = ChaCha8Rng::from_seed([9u8; 32]);
            let param = setup::<Fr, Blake2s>(
                poly_size,
                1,
                &mut rng,
                Some(num_rows),
                Some(inverse_rate),
                Some(8),
            );
            let (pp, _) = trim::<Fr, Blake2s>(&param, poly_size, 1);
            let word = random_matrix(num_rows, poly_size, &mut rng);
            let mut transcript = TestTranscript::new(());
            let comm = commit_and_write(&pp, &word, &mut transcript);
            assert_eq!(comm.codeword.len(), num_rows);
            assert!(comm
                .codeword
                .iter()
                .all(|row| row.len() == inverse_rate * poly_size));
        }
    }

    #[test]
    fn test_row_major_point_split_matches_direct_mle() {
        let num_rows = 4usize;
        let row_size = 8usize;
        let num_vars = 3usize;
        let mut rng = ChaCha8Rng::from_seed([17u8; 32]);
        let word = random_matrix(num_rows, row_size, &mut rng);
        let full_point = (0..5).map(|_| Fr::random(&mut rng)).collect::<Vec<_>>();

        let flat = word.iter().flatten().copied().collect::<Vec<_>>();
        let direct = eval_mle_from_evals(&flat, &full_point);
        let (z_left, z_right) = qabase_split_evaluation_point(&full_point, num_rows, num_vars);
        let weights = qabase_row_weights_from_z_left(num_rows, &z_left);
        let zero = vec![Fr::ZERO; num_rows];
        let (eval_msg, _) = linear_combine_rows_pair_parallel(&word, &weights, &zero).unwrap();
        let decomposed = eval_mle_from_evals(&eval_msg, &z_right);
        assert_eq!(direct, decomposed);
    }

    #[test]
    fn test_full_two_layer_gkr_rate_2_and_4() {
        for inverse_rate in [2usize, 4usize] {
            let num_vars = 6usize;
            let poly_size = 1usize << num_vars;
            let num_rows = 4usize;
            let mut rng = ChaCha8Rng::from_seed([71u8; 32]);
            let param = setup::<Fr, Blake2s>(
                poly_size,
                1,
                &mut rng,
                Some(num_rows),
                Some(inverse_rate),
                Some(8),
            );
            let (pp, vp) = trim::<Fr, Blake2s>(&param, poly_size, 1);
            let word = random_matrix(num_rows, poly_size, &mut rng);

            let full_point = (0..(num_vars + 2))
                .map(|_| Fr::random(&mut rng))
                .collect::<Vec<_>>();
            let (z_left, z_right) = qabase_split_evaluation_point(&full_point, num_rows, num_vars);
            let flat = word.iter().flatten().copied().collect::<Vec<_>>();
            let claimed_value = eval_mle_from_evals(&flat, &full_point);

            let mut prover_transcript = TestTranscript::new(());
            let comm = commit_and_write(&pp, &word, &mut prover_transcript);
            let prover_output = prove_qabase_open_full_two_layer_gkr(
                &pp,
                &word,
                &comm,
                z_left.clone(),
                z_right.clone(),
                claimed_value,
                &mut prover_transcript,
            )
            .unwrap();
            assert_eq!(prover_output.endpoint_commitment_count, 2 * inverse_rate,);
            assert!(prover_output.unique_opening_point_count < prover_output.opening_claim_count);

            let proof = prover_transcript.into_proof();
            let mut verifier_transcript = TestTranscript::from_proof((), proof.as_slice());
            let (ok, verifier_output) = verify_qabase_open_full_two_layer_gkr(
                &vp,
                &comm,
                z_left,
                z_right,
                claimed_value,
                &mut verifier_transcript,
            )
            .unwrap();
            assert!(ok);
            assert_eq!(prover_output.query_indices, verifier_output.query_indices,);
        }
    }

    #[test]
    fn test_dp23_merged_rate_2_and_4() {
        for inverse_rate in [2usize, 4usize] {
            let num_vars = 6usize;
            let poly_size = 1usize << num_vars;
            let num_rows = 8usize;
            let mut rng = ChaCha8Rng::from_seed([73u8; 32]);
            let param = setup::<Fr, Blake2s>(
                poly_size,
                1,
                &mut rng,
                Some(num_rows),
                Some(inverse_rate),
                Some(8),
            );
            let (pp, vp) = trim::<Fr, Blake2s>(&param, poly_size, 1);
            let word = random_matrix(num_rows, poly_size, &mut rng);
            let full_point = (0..(num_vars + 3))
                .map(|_| Fr::random(&mut rng))
                .collect::<Vec<_>>();
            let (z_left, z_right) = qabase_split_evaluation_point(&full_point, num_rows, num_vars);
            let flat = word.iter().flatten().copied().collect::<Vec<_>>();
            let claimed_value = eval_mle_from_evals(&flat, &full_point);

            let mut prover_transcript = TestTranscript::new(());
            let comm = commit_and_write(&pp, &word, &mut prover_transcript);
            let prover_output = prove_qabase_open_dp23_merged(
                &pp,
                &word,
                &comm,
                z_left.clone(),
                z_right.clone(),
                claimed_value,
                &mut prover_transcript,
            )
            .unwrap();
            assert_eq!(prover_output.endpoint_commitment_count, inverse_rate);

            let proof = prover_transcript.into_proof();
            let mut verifier_transcript = TestTranscript::from_proof((), proof.as_slice());
            let (ok, verifier_output) = verify_qabase_open_dp23_merged(
                &vp,
                &comm,
                z_left,
                z_right,
                claimed_value,
                &mut verifier_transcript,
            )
            .unwrap();
            assert!(ok);
            assert_eq!(prover_output.query_indices, verifier_output.query_indices);
        }
    }

    #[test]
    fn test_wrong_claimed_value_is_rejected_by_prover() {
        let num_vars = 5usize;
        let poly_size = 1usize << num_vars;
        let num_rows = 4usize;
        let mut rng = ChaCha8Rng::from_seed([81u8; 32]);
        let param = setup::<Fr, Blake2s>(poly_size, 1, &mut rng, Some(num_rows), Some(2), Some(4));
        let (pp, _) = trim::<Fr, Blake2s>(&param, poly_size, 1);
        let word = random_matrix(num_rows, poly_size, &mut rng);
        let point = (0..(num_vars + 2))
            .map(|_| Fr::random(&mut rng))
            .collect::<Vec<_>>();
        let (z_left, z_right) = qabase_split_evaluation_point(&point, num_rows, num_vars);

        let mut transcript = TestTranscript::new(());
        let comm = commit_and_write(&pp, &word, &mut transcript);
        let result = prove_qabase_open_full_two_layer_gkr(
            &pp,
            &word,
            &comm,
            z_left,
            z_right,
            Fr::random(&mut rng),
            &mut transcript,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_root_mismatch_rejects_without_panic() {
        let num_vars = 5usize;
        let poly_size = 1usize << num_vars;
        let num_rows = 4usize;
        let mut rng = ChaCha8Rng::from_seed([91u8; 32]);
        let param = setup::<Fr, Blake2s>(poly_size, 1, &mut rng, Some(num_rows), Some(2), Some(4));
        let (pp, vp) = trim::<Fr, Blake2s>(&param, poly_size, 1);
        let word = random_matrix(num_rows, poly_size, &mut rng);
        let point = (0..(num_vars + 2))
            .map(|_| Fr::random(&mut rng))
            .collect::<Vec<_>>();
        let (z_left, z_right) = qabase_split_evaluation_point(&point, num_rows, num_vars);
        let flat = word.iter().flatten().copied().collect::<Vec<_>>();
        let value = eval_mle_from_evals(&flat, &point);

        let mut prover_transcript = TestTranscript::new(());
        let comm = commit_and_write(&pp, &word, &mut prover_transcript);
        prove_qabase_open_full_two_layer_gkr(
            &pp,
            &word,
            &comm,
            z_left.clone(),
            z_right.clone(),
            value,
            &mut prover_transcript,
        )
        .unwrap();
        let mut proof = prover_transcript.into_proof();
        proof[0] ^= 1;

        let mut verifier_transcript = TestTranscript::from_proof((), proof.as_slice());
        let (ok, _) = verify_qabase_open_full_two_layer_gkr(
            &vp,
            &comm,
            z_left,
            z_right,
            value,
            &mut verifier_transcript,
        )
        .unwrap();
        assert!(!ok);
    }
}
