use crate::util::pcs_field::PcsField;
use crate::util::avx_int_types::BlazeField;
use blake2b_simd::{
    many::{hash_many, HashManyJob},
    Hash as BHash, Params, State, OUTBYTES,
};
use generic_array::GenericArray;
use plonky2_util::log2_strict;
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator, ParallelIterator,
    ParallelSlice, ParallelSliceMut,
};
use sha3::digest::{Digest, FixedOutput, HashMarker, OutputSizeUser, Reset};
pub use sha3::{
    digest::{FixedOutputReset, Output, Update},
    Keccak256,
};
use std::fmt::Debug;
use std::time::Instant;

pub use blake2::Blake2s256;
use generic_array::{
    typenum::{U128, U16, U32, U64},
    ArrayLength,
};
pub use poseidon::{self, Poseidon};

pub trait Hash:
    'static + Sized + Clone + Debug + FixedOutputReset + Default + Update + HashMarker
{
    const HYPERFOLD_MERKLE: bool = false;

    fn new() -> Self {
        Self::default()
    }

    fn hash_pair(left: &[u8], right: &[u8]) -> Output<Self> {
        let mut hasher = Self::new();
        hasher.update(left);
        hasher.update(right);
        hasher.finalize_fixed()
    }

    fn update_blaze_field<F: BlazeField>(&mut self, el: &F) {
        Digest::update(self, el.to_le_bytes());
    }
    fn update_field_element(&mut self, field: &impl PcsField) {
        Digest::update(self, field.to_repr());
    }

    fn hash_field_pair<F: PcsField>(left: &F, right: &F) -> Output<Self> {
        let mut hasher = Self::new();
        hasher.update_field_element(left);
        hasher.update_field_element(right);
        hasher.finalize_fixed()
    }

    fn update_consec_field_pairs(values: &Vec<impl PcsField>) -> Vec<Output<Self>> {
        let log_v = log2_strict(values.len());
        let mut hashes = vec![Output::<Self>::default(); (values.len() >> 1)];
        hashes.par_iter_mut().enumerate().for_each(|(i, mut hash)| {
            let mut hasher = Self::new();
            hasher.update_field_element(&values[i + i]);
            hasher.update_field_element(&values[i + i + 1]);
            *hash = hasher.finalize_fixed();
        });
        hashes
    }

    fn update_consec_hash_pairs(values: &Vec<Output<Self>>) -> Vec<Output<Self>> {
        let log_v = log2_strict(values.len());
        let oracle = values
            .par_chunks_exact(2)
            .map(|ys| {
                let mut hasher = Self::new();
                let mut hash = Output::<Self>::default();
                hasher.update(&ys[0]);
                hasher.update(&ys[1]);
                hasher.finalize_fixed()
            })
            .collect::<Vec<_>>();
        oracle
    }

    fn digest(data: impl AsRef<[u8]>) -> Output<Self> {
        let mut hasher = Self::default();
        hasher.update(data.as_ref());
        hasher.finalize()
    }
}

impl Hash for Keccak256 {}

impl Hash for Blake2s256 {}

/// Native BLAKE3-256, used by controlled cross-implementation benchmarks.
#[derive(Clone, Debug)]
pub struct Blake3Digest<const HYPERFOLD_MERKLE: bool>(blake3::Hasher);
pub type Blake3 = Blake3Digest<false>;

/// BLAKE3 with HyperFold role separation for mixed BaseFold Merkle trees.
pub type HyperfoldMerkleBlake3 = Blake3Digest<true>;
impl<const HF: bool> Default for Blake3Digest<HF> {
    fn default() -> Self { Self(blake3::Hasher::new()) }
}
impl<const HF: bool> HashMarker for Blake3Digest<HF> {}
impl<const HF: bool> OutputSizeUser for Blake3Digest<HF> { type OutputSize = U32; }
impl<const HF: bool> Update for Blake3Digest<HF> {
    fn update(&mut self, bytes: &[u8]) { self.0.update(bytes); }
}
impl<const HF: bool> Reset for Blake3Digest<HF> {
    fn reset(&mut self) { self.0.reset(); }
}
impl<const HF: bool> FixedOutput for Blake3Digest<HF> {
    fn finalize_into(self, out: &mut Output<Self>) { out.copy_from_slice(self.0.finalize().as_bytes()); }
}
impl<const HF: bool> FixedOutputReset for Blake3Digest<HF> {
    fn finalize_into_reset(&mut self, out: &mut Output<Self>) {
        out.copy_from_slice(self.0.finalize().as_bytes()); self.0.reset();
    }
}
impl<const HF: bool> Hash for Blake3Digest<HF> {
    const HYPERFOLD_MERKLE: bool = HF;
    #[inline]
    fn hash_pair(left: &[u8], right: &[u8]) -> Output<Self> {
        let len = left.len() + right.len();
        if len > 64 {
            let mut hasher = blake3::Hasher::new();
            hasher.update(left);
            hasher.update(right);
            return *Output::<Self>::from_slice(hasher.finalize().as_bytes());
        }
        let mut bytes = [0; 64];
        bytes[..left.len()].copy_from_slice(left);
        bytes[left.len()..len].copy_from_slice(right);
        *Output::<Self>::from_slice(blake3::hash(&bytes[..len]).as_bytes())
    }

    #[inline]
    fn hash_field_pair<F: PcsField>(left: &F, right: &F) -> Output<Self> {
        Self::hash_pair(left.to_repr().as_ref(), right.to_repr().as_ref())
    }
}

impl Hash for Blake2s {
    fn update_consec_field_pairs(values: &Vec<impl PcsField>) -> Vec<Output<Self>> {
        let v = values
            .par_chunks_exact(2)
            .map(|c| [c[0].to_repr().as_ref(), c[1].to_repr().as_ref()].concat())
            .collect::<Vec<Vec<u8>>>();
        let mut params = Params::new();
        params.hash_length(Self::OUTPUTLEN);
        let mut jobs = v
            .iter()
            .map(|v| HashManyJob::new(&params, v))
            .collect::<Vec<HashManyJob>>();

        hash_many(jobs.iter_mut());
        let mut output = Vec::with_capacity(v.len());
        for job in jobs.iter() {
            output.push(*GenericArray::from_slice(job.to_hash().as_bytes()));
        }
        output
    }
    fn new() -> Self {
        Self::default()
    }

    fn update_field_element(&mut self, field: &impl PcsField) {
        Digest::update(self, field.to_repr());
    }

    fn update_consec_hash_pairs(values: &Vec<Output<Self>>) -> Vec<Output<Self>> {
        let v = values
            .par_chunks_exact(2)
            .map(|c| [c[0], c[1]].concat())
            .collect::<Vec<Vec<u8>>>();

        let mut params = Params::new();
        params.hash_length(Self::OUTPUTLEN);
        let now = Instant::now();
        let mut jobs = v
            .iter()
            .map(|v| HashManyJob::new(&params, v))
            .collect::<Vec<HashManyJob>>();

        hash_many(jobs.iter_mut());

        let outputs: Vec<Output<Self>> = jobs
            .iter()
            .map(|job| *GenericArray::from_slice(job.to_hash().as_bytes()))
            .collect();

        outputs
    }

    fn digest(data: impl AsRef<[u8]>) -> Output<Self> {
        let mut hasher = Self::new();
        Update::update(&mut hasher, data.as_ref());
        hasher.finalize_fixed()
    }
}

#[derive(Clone, Debug)]
pub struct Blake2s {
    state: State,
}

impl Blake2s {
    const OUTPUTLEN: usize = 32;
    fn new() -> Self {
        let mut params = Params::new();
        params.hash_length(Self::OUTPUTLEN);
        Self {
            state: params.to_state(),
        }
    }
}
impl Default for Blake2s {
    fn default() -> Self {
        Self::new()
    }
}

impl HashMarker for Blake2s {}

impl FixedOutputReset for Blake2s {
    /// Write result into provided array and reset the hasher state.
    fn finalize_into_reset(&mut self, out: &mut Output<Self>) {
        let output = self.state.finalize();
        *out = *GenericArray::from_slice(output.as_bytes());
        *self = Self::new();
    }
}

impl Reset for Blake2s {
    fn reset(&mut self) {
        let mut params = Params::new();
        params.hash_length(Self::OUTPUTLEN);
        *self = Self::new();
    }
}

impl FixedOutput for Blake2s {
    fn finalize_into(self, out: &mut Output<Self>) {
        let output = self.state.finalize();
        *out = *GenericArray::from_slice(output.as_bytes());
    }
}

impl Update for Blake2s {
    fn update(&mut self, data: &[u8]) {
        self.state.update(data);
    }
}

impl OutputSizeUser for Blake2s {
    type OutputSize = U32;
    fn output_size() -> usize {
        return Self::OUTPUTLEN;
    }
}
