pub(crate) mod d3;

use crate::util::pcs_field::PcsField;
use crate::pcs::Commitment;
use crate::piop::sum_check::{
    classic::{ClassicSumCheck, CoefficientsProver},
    eq_xy_eval, SumCheck as _, VirtualPolynomial,
};
use crate::{
    pcs::{
        multilinear::validate_input,
        AdditiveCommitment, Evaluation, Point, PolynomialCommitmentScheme,
    },
    poly::{multilinear::MultilinearPolynomial, Polynomial},
    util::{
        arithmetic::{div_ceil, horner, inner_product, steps, BatchInvert, Field},
        code::{
            binary_rs::{BinarySubspace, OnTheFlyTwiddleAccess, TwiddleAccess},
        },
        expression::{Expression, Query, Rotation},
        hash::{Hash, Output},
        new_fields::{Mersenne127, Mersenne61},
        parallel::{num_threads, parallelize, parallelize_iter},
        transcript::{FieldTranscript, TranscriptRead, TranscriptWrite},
        BigUint, Deserialize, DeserializeOwned, Itertools, Serialize,
    },
    Error,
};
use aes::cipher::{KeyIvInit, StreamCipher, StreamCipherSeek};
use core::fmt::Debug;
use core::ptr::addr_of;
use ctr;
use ff::BatchInverter;
use generic_array::GenericArray;
use halo2_curves::bn256::{Bn256, Fr};
use rayon::iter::IntoParallelIterator;
use std::{collections::HashMap, iter, ops::Deref, sync::Arc, time::{Duration, Instant}};

use plonky2_util::{reverse_bits, reverse_index_bits_in_place};
use rand_chacha::{
    rand_core::{RngCore, SeedableRng},
    ChaCha12Rng, ChaCha8Rng,
};
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator, ParallelIterator,
    ParallelSlice, ParallelSliceMut,
};
use std::{borrow::Cow, marker::PhantomData, mem::size_of, slice};

//The most fundamental building block of basefold is the polynomial. Currently, polynomial's are just expressed as vectors of field elements. Sometimes, vectors are in coefficient form and sometimes they are in evaluation form. Additionally, many functions make assumptions on the order of evaluations of a polynomial. There are two orderings that are used. The first ordering (which we label Type1Polynomial) places "folding pairs" next to each other, for increased parallelizability. eg, the evaluations are as follows:

//Type1Polynomial: vec![P(x1,y1,z1), P(x1,y1,z2), P(x1,y2,z3), P(x1,y2,z4), P(x2,y3,z5), P(x2,y3,z6), P(x2,y4,z7), P(x2,y4,z8)]

//Type2Polynomial has it in the ordering that is described in the Basefold paper, which also lends itself well to fast encoding
//Type2Polynomial:  vec![P(x1,y1,z1), P(x2,y3,z5), P(x1,y2,z3), P(x2,y4,z7), P(x1,y1,z2), P(x2,y3,z6), P(x1,y2,z4), P(x2,y4,z8)]

//Type1Polynomial is a bit-reversal of Type2Polynomial, where the transformation can be done by the function `reverse_index_bits_in_place`, which was taken from `plonky2`.

//Finally, sometimes Type2Polynomial contains coefficients rather than evaluations, in that case it just means that when encoded, it yields evaluations in Type2 order.

#[derive(Clone, Debug, Default, Serialize, Deserialize, Eq, PartialEq)]
pub struct Type1Polynomial<F: PcsField> {
    pub poly: Vec<F>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, Eq, PartialEq)]
pub struct Type2Polynomial<F: PcsField> {
    pub poly: Vec<F>,
}

type SumCheck<F> = ClassicSumCheck<CoefficientsProver<F>>;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BasefoldParams<F: PcsField> {
    log_rate: usize,
    num_verifier_queries: usize,
    pub num_vars: usize,
    pub num_rounds: Option<usize>,
    table_w_weights: Arc<Vec<Vec<(F, F)>>>,
    table: Arc<Vec<Vec<F>>>,
    rng: ChaCha8Rng,
    rs_basecode: bool,
    #[serde(default)]
    explicit_random_twiddles: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BasefoldProverParams<F: PcsField> {
    pub log_rate: usize,
    table_w_weights: Arc<Vec<Vec<(F, F)>>>,
    pub table: Arc<Vec<Vec<F>>>,
    num_verifier_queries: usize,
    pub num_vars: usize,
    num_rounds: usize,
    rs_basecode: bool,
    code_type: String,
    #[serde(default)]
    multiproof: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BasefoldVerifierParams<F: PcsField> {
    rng: ChaCha8Rng,
    pub num_vars: usize,
    log_rate: usize,
    num_verifier_queries: usize,
    pub num_rounds: usize,
    table_w_weights: Arc<Vec<Vec<(F, F)>>>,
    #[serde(default)]
    qa_diagonal: Vec<F>,
    rs_basecode: bool,
    code_type: String,
    #[serde(default)]
    multiproof: bool,
}

impl<F: PcsField> BasefoldParams<F> {
    /// (log inverse rate, sampled paths, log terminal message size).
    pub fn benchmark_parameters(&self) -> (usize, usize, usize) {
        let rounds = self.num_rounds.unwrap_or(self.num_vars);
        (self.log_rate, self.num_verifier_queries, self.num_vars - rounds)
    }
}

impl<F: PcsField> BasefoldProverParams<F> {
    /// (log inverse rate, sampled paths, log terminal message size).
    pub fn benchmark_parameters(&self) -> (usize, usize, usize) {
        (self.log_rate, self.num_verifier_queries, self.num_vars - self.num_rounds)
    }
}

impl<F: PcsField> BasefoldVerifierParams<F> {
    /// (log inverse rate, sampled paths, log terminal message size).
    pub fn benchmark_parameters(&self) -> (usize, usize, usize) {
        (self.log_rate, self.num_verifier_queries, self.num_vars - self.num_rounds)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound(serialize = "F: Serialize", deserialize = "F: DeserializeOwned"))]
pub struct BasefoldCommitment<F: PcsField, H: Hash> {
    pub codeword: Type1Polynomial<F>,
    codeword_tree: Vec<Vec<Output<H>>>,

    // Batch Merkle commitment used by `batch_open`.
    //
    // When several BaseFold codewords are committed together, we also build a
    // vector-leaf Merkle tree whose i-th leaf hashes all sibling-pair openings
    // at position i across the batch:
    //   H(C_0[2i], C_0[2i+1], ..., C_{m-1}[2i], C_{m-1}[2i+1]).
    //
    // This allows the batch opening to authenticate all committed codewords at
    // a queried position with one Merkle path, rather than one Merkle path per
    // codeword. The full tree is stored only on the first prover commitment in
    // the batch; every verifier commitment stores the public batch root.
    pub batch_codeword_tree: Vec<Vec<Output<H>>>,
    pub batch_root: Option<Output<H>>,

    pub bh_evals: Type1Polynomial<F>,
}

impl<F: PcsField, H: Hash> Default for BasefoldCommitment<F, H> {
    fn default() -> Self {
        Self {
            codeword: Type1Polynomial { poly: Vec::new() },
            codeword_tree: vec![vec![Output::<H>::default()]],
            batch_codeword_tree: Vec::new(),
            batch_root: None,
            bh_evals: Type1Polynomial { poly: Vec::new() },
        }
    }
}

impl<F: PcsField, H: Hash> BasefoldCommitment<F, H> {
    fn from_root(root: Output<H>) -> Self {
        Self {
            codeword: Type1Polynomial { poly: Vec::new() },
            codeword_tree: vec![vec![root]],
            batch_codeword_tree: Vec::new(),
            batch_root: None,
            bh_evals: Type1Polynomial { poly: Vec::new() },
        }
    }

    /// Drop prover-only codeword and Merkle-tree data while retaining the
    /// roots needed to verify an opening.  This is used for commitments stored
    /// in preprocessed verifier parameters.
    pub(crate) fn verifier_only(&self) -> Self {
        let root = self.codeword_tree[self.codeword_tree.len() - 1][0].clone();
        let mut commitment = Self::from_root(root);
        commitment.batch_root = self.batch_root.clone();
        commitment
    }
}
impl<F: PcsField, H: Hash> PartialEq for BasefoldCommitment<F, H> {
    fn eq(&self, other: &Self) -> bool {
        self.codeword.poly.eq(&other.codeword.poly)
            && self.codeword_tree.eq(&other.codeword_tree)
            && self.batch_codeword_tree.eq(&other.batch_codeword_tree)
            && self.batch_root.eq(&other.batch_root)
            && self.bh_evals.poly.eq(&other.bh_evals.poly)
    }
}

impl<F: PcsField, H: Hash> Eq for BasefoldCommitment<F, H> {}

pub trait BasefoldExtParams: Debug {
    fn get_reps() -> usize;

    fn get_rate() -> usize;

    fn get_basecode_rounds() -> usize;

    fn get_rs_basecode() -> bool;

    fn get_code_type() -> String;
}

#[derive(Debug)]
pub struct Basefold<F: PcsField, H: Hash, V: BasefoldExtParams>(PhantomData<(F, H, V)>);

impl<F: PcsField, H: Hash, V: BasefoldExtParams> Clone for Basefold<F, H, V> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<F: PcsField, H: Hash> AsRef<[Output<H>]> for BasefoldCommitment<F, H> {
    fn as_ref(&self) -> &[Output<H>] {
        let root = &self.codeword_tree[self.codeword_tree.len() - 1][0];
        slice::from_ref(root)
    }
}

impl<F: PcsField, H: Hash> AsRef<Output<H>> for BasefoldCommitment<F, H> {
    fn as_ref(&self) -> &Output<H> {
        let root = &self.codeword_tree[self.codeword_tree.len() - 1][0];
        &root
    }
}
impl<F: PcsField, H: Hash> AdditiveCommitment<F> for BasefoldCommitment<F, H> {
    fn sum_with_scalar<'a>(
        scalars: impl IntoIterator<Item = &'a F> + 'a,
        bases: impl IntoIterator<Item = &'a Self> + 'a,
    ) -> Self {
        let bases = bases.into_iter().collect_vec();

        let scalars = scalars.into_iter().collect_vec();
        let bases = bases.into_iter().collect_vec();
        let k = bases[0].bh_evals.poly.len();

        if super::quasar_gpu::enabled::<F>() && !bases[0].codeword.poly.is_empty() {
            let values = bases.iter().map(|b| b.codeword.poly.as_slice()).collect_vec();
            let weights = scalars.iter().map(|s| **s).collect_vec();
            let poly = super::quasar_gpu::linear_combination(&values, &weights).unwrap();
            let cw = Type1Polynomial { poly };
            let tree = merkelize::<F,H>(&cw);
            return Self { codeword: cw, bh_evals: Type1Polynomial { poly: Vec::new() },
                codeword_tree: tree, batch_codeword_tree: Vec::new(), batch_root: None };
        }

        let mut new_codeword = vec![F::ZERO; bases[0].codeword.poly.len()];
        new_codeword
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, mut c)| {
                for j in 0..bases.len() {
                    *c += *scalars[j] * bases[j].codeword.poly[i];
                }
            });

        let mut new_bh_eval = vec![F::ZERO; k];
        new_bh_eval
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, mut c)| {
                for j in 0..bases.len() {
                    *c += *scalars[j] * bases[j].bh_evals.poly[i];
                }
            });

        let cw = Type1Polynomial { poly: new_codeword };
        let tree = merkelize::<F, H>(&cw);

        Self {
            codeword: cw,
            bh_evals: Type1Polynomial { poly: Vec::new() },
            codeword_tree: tree,
            batch_codeword_tree: Vec::new(),
            batch_root: None,
        }
    }
}

fn commit_without_individual_tree<F, H>(
    pp: &BasefoldProverParams<F>,
    poly: &MultilinearPolynomial<F>,
) -> Result<BasefoldCommitment<F, H>, Error>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
{
    let p = Type2Polynomial {
        poly: poly.evals().to_vec(),
    };
    let (coeffs, bh_evals) = interpolate_over_boolean_hypercube_with_copy(&p);
    drop(p);

    let codeword = if pp.rs_basecode {
        let basecode = if pp.code_type == "random_explicit_fft_gold" { encode_rs_gold_fft(
            &coeffs, 1 << pp.log_rate, 1 << (pp.num_vars - pp.num_rounds),
        ) } else { encode_rs_basecode(
            &coeffs,
            1 << pp.log_rate,
            1 << (pp.num_vars - pp.num_rounds),
        ) };
        assert_eq!(basecode.poly.len() > 0, true);

        evaluate_over_foldable_domain_2(
            pp.num_vars - pp.num_rounds + pp.log_rate,
            pp.log_rate,
            basecode,
            &pp.table,
        )
    } else {
        evaluate_over_foldable_domain(pp.log_rate, coeffs, &pp.table, pp.code_type.clone())
    };

    Ok(BasefoldCommitment {
        codeword,
        // Filled by `commit` for singleton commitments, or replaced by the
        // vector-leaf batch root in optimized `batch_commit`.
        codeword_tree: vec![vec![Output::<H>::default()]],
        batch_codeword_tree: Vec::new(),
        batch_root: None,
        bh_evals,
    })
}

impl<F, H, V> Basefold<F, H, V>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
    V: BasefoldExtParams,
{
    /// Explicit random-code parameters for controlled benchmarks. Public
    /// twiddles are uniform nonzero field elements; defaults remain unchanged.
    pub fn setup_random_with_parameters(
        poly_size: usize,
        log_rate: usize,
        queries: usize,
        terminal_log: usize,
        mut rng: impl RngCore,
    ) -> Result<BasefoldParams<F>, Error> {
        if !poly_size.is_power_of_two() || queries == 0 || terminal_log >= log2_strict(poly_size) || log_rate > 5 {
            return Err(Error::InvalidPcsParam("invalid explicit BaseFold parameters".into()));
        }
        let legacy_rng = ChaCha8Rng::from_rng(&mut rng).map_err(|e| Error::InvalidPcsParam(e.to_string()))?;
        let levels = log2_strict(poly_size) + log_rate;
        let table = (0..levels)
            .map(|level| {
                (0..(1usize << level.max(1)))
                    .map(|_| loop {
                        let value = F::random(&mut rng);
                        if value != F::ZERO {
                            break value;
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let table_w_weights = table.par_iter().map(|twiddles| {
            let mut inverse: Vec<_> = twiddles.par_iter().map(|&x| -x - x).collect();
            inverse.par_chunks_mut(1 << 16).for_each(|chunk| {
                chunk.iter_mut().batch_invert();
            });
            let shift = usize::BITS - twiddles.len().ilog2();
            (0..twiddles.len()).into_par_iter().map(|i| {
                let j = i.reverse_bits() >> shift;
                (twiddles[j], inverse[j])
            }).collect()
        }).collect();
        Ok(BasefoldParams {
            log_rate, num_verifier_queries: queries, num_vars: log2_strict(poly_size),
            num_rounds: Some(log2_strict(poly_size)-terminal_log),
            table_w_weights: Arc::new(table_w_weights), table: Arc::new(table), rng: legacy_rng, rs_basecode: false, explicit_random_twiddles: true,
        })
    }

    /// Explicit RS bottom for the code-switching backend comparison.
    pub fn setup_rs_with_parameters(size:usize,rate:usize,queries:usize,terminal:usize,rng:impl RngCore)->Result<BasefoldParams<F>,Error>{
        let mut p=Self::setup_random_with_parameters(size,rate,queries,terminal,rng)?;
        p.rs_basecode=true;
        Ok(p)
    }
}

impl<F, H, V> Basefold<F, H, V>
where F: PcsField + Serialize + DeserializeOwned, H: Hash, V: BasefoldExtParams {
    fn open_from_commitment(
        pp: &BasefoldProverParams<F>, comm: &BasefoldCommitment<F,H>,
        point: &Vec<F>, eval: &F, transcript: &mut impl TranscriptWrite<Output<H>,F>,
    ) -> Result<(), Error> {
        Self::open_from_components(pp,&comm.codeword,&comm.codeword_tree,&comm.bh_evals,point,eval,transcript)
    }
    fn open_from_components(
        pp: &BasefoldProverParams<F>, codeword: &Type1Polynomial<F>, tree: &Vec<Vec<Output<H>>>,
        bh: &Type1Polynomial<F>, point: &Vec<F>, eval: &F,
        transcript: &mut impl TranscriptWrite<Output<H>,F>,
    ) -> Result<(), Error> {
        if point.len() != pp.num_vars {
            return Err(Error::InvalidPcsOpen("BaseFold point dimension".into()));
        }
        let claimed_eval = *eval;
        // The native codeword/bh table is bit reversed. Match the public MLE
        // convention used by MultilinearPolynomial::evaluate at the PCS boundary.
        let native_point = point.iter().rev().copied().collect_vec();
        let point = &native_point;
        let (trees, sum_check_oracles, mut oracles, mut bh_evals, mut eq, eval) = commit_phase_components::<F,H>(
            &point,
            codeword, tree, bh,
            transcript,
            pp.num_vars,
            pp.num_rounds,
            &pp.table_w_weights,
            pp.code_type.clone(),
            pp.log_rate,
            &mut FoldStageTiming::default(),
            tree.len() < codeword.poly.len().ilog2() as usize,
        );

        if eval != claimed_eval {
            return Err(Error::InvalidPcsOpen("BaseFold claimed evaluation mismatch".into()));
        }

        transcript.write_field_element(&eval)?;

        if pp.num_rounds < pp.num_vars {
            transcript.write_field_elements(&bh_evals.poly)?;
            transcript.write_field_elements(&eq.poly)?;
        }

        // The terminal word and sumcheck data must be fixed before sampling paths.
        transcript.write_field_elements(&oracles.last().unwrap().poly)?;
        let (queried_els, _) =
            query_phase::<F,H>(transcript, codeword, &oracles, pp.num_verifier_queries);

        //write query paths
        if pp.multiproof {
            for round in 0..pp.num_rounds {
                let mut leaves = std::collections::BTreeMap::new();
                for query in &queried_els { leaves.insert(query.1[round] >> 1, query.0[round]); }
                for (_, (a,b)) in leaves { transcript.write_field_element(&a)?; transcript.write_field_element(&b)?; }
            }
        } else {
            queried_els.iter().flat_map(|q| &q.0).for_each(|query| {
                transcript.write_field_element(&query.0).unwrap();
                transcript.write_field_element(&query.1).unwrap();
            });
        }

        //write merkle paths
        if pp.multiproof {
            for round in 0..pp.num_rounds {
                let leaves = queried_els.iter().map(|q| q.1[round] >> 1).collect_vec();
                let tree = if round == 0 { tree } else { &trees[round-1] };
                crate::util::merkle_multiproof::write::<F,H>(tree, &leaves, transcript)?;
            }
        } else {
            for (_, indices) in &queried_els {
                for (round, &index) in indices.iter().enumerate() {
                    let (tree, word) = if round == 0 {
                        (tree, codeword)
                    } else {
                        (&trees[round-1], &oracles[round-1])
                    };
                    write_standalone_merkle_path::<H, F>(tree, word, index, transcript)?;
                }
            }
        }

        Ok(())
    }

}

impl<F, H, V> PolynomialCommitmentScheme<F> for Basefold<F, H, V>
where
    F: PcsField + Serialize + DeserializeOwned,
    H: Hash,
    V: BasefoldExtParams,
{
    type Param = BasefoldParams<F>;
    type ProverParam = BasefoldProverParams<F>;
    type VerifierParam = BasefoldVerifierParams<F>;
    type Polynomial = MultilinearPolynomial<F>;
    type Commitment = BasefoldCommitment<F, H>;
    type CommitmentChunk = Output<H>;

    fn setup(poly_size: usize, _: usize, rng: impl RngCore) -> Result<Self::Param, Error> {
        let log_rate = V::get_rate();
        let mut test_rng = ChaCha8Rng::from_entropy();
        let (table_w_weights, table) = if V::get_code_type() == "binary_rs" {
            get_table_additive_binary(poly_size, log_rate)
        } else {
            get_table_aes(poly_size, log_rate, &mut test_rng)
        };
        let mut rs_basecode = false;
        if V::get_rs_basecode() == true && V::get_basecode_rounds() > 0 {
            rs_basecode = true;
        }
        Ok(BasefoldParams {
            log_rate: log_rate,
            num_verifier_queries: V::get_reps(),
            num_vars: log2_strict(poly_size),
            num_rounds: Some(log2_strict(poly_size) - V::get_basecode_rounds()),
            table_w_weights: Arc::new(table_w_weights),
            table: Arc::new(table),
            rng: test_rng.clone(),
            rs_basecode: rs_basecode,
            explicit_random_twiddles: false,
        })
    }
    fn trim(
        param: &Self::Param,
        poly_size: usize,
        batch_size: usize,
    ) -> Result<(Self::ProverParam, Self::VerifierParam), Error> {
        let mut rounds = param.num_vars;
        if param.num_rounds.is_some() {
            rounds = param.num_rounds.unwrap();
        }

        Ok((
            BasefoldProverParams {
                log_rate: param.log_rate,
                table_w_weights: param.table_w_weights.clone(),
                table: param.table.clone(),
                num_verifier_queries: param.num_verifier_queries,
                num_vars: param.num_vars,
                num_rounds: rounds,
                rs_basecode: param.rs_basecode,
                code_type: if param.explicit_random_twiddles { "random_explicit".into() } else { V::get_code_type() },
                multiproof: false,
            },
            BasefoldVerifierParams {
                rng: param.rng.clone(),
                num_vars: param.num_vars,
                log_rate: param.log_rate,
                num_verifier_queries: param.num_verifier_queries,
                num_rounds: rounds,
                table_w_weights: param.table_w_weights.clone(),
                qa_diagonal: vec![],
                rs_basecode: param.rs_basecode,
                code_type: if param.explicit_random_twiddles { "random_explicit".into() } else { V::get_code_type() },
                multiproof: false,
            },
        ))
    }

    fn commit(pp: &Self::ProverParam, poly: &Self::Polynomial) -> Result<Self::Commitment, Error> {
        // Single-polynomial commitment keeps the original behavior: encode the
        // polynomial and build its ordinary Merkle tree. Batched commitments
        // below use `commit_without_individual_tree` so that QABase does not
        // build m ordinary trees and then an extra vector-leaf tree.
        let mut comm = commit_without_individual_tree::<F, H>(pp, poly)?;
        comm.codeword_tree = if !pp.multiproof && pp.code_type == "random_explicit" && pp.num_vars >= 30 {
            merkelize_compact::<F,H>(&comm.codeword)
        } else {
            merkelize::<F, H>(&comm.codeword)
        };
        Ok(comm)
    }

    fn batch_commit_and_write<'a>(
        pp: &Self::ProverParam,
        polys: impl IntoIterator<Item = &'a Self::Polynomial>,
        transcript: &mut impl TranscriptWrite<Self::CommitmentChunk, F>,
    ) -> Result<Vec<Self::Commitment>, Error>
    where
        Self::Polynomial: 'a,
    {
        let comms = Self::batch_commit(pp, polys)?;
        let mut roots = Vec::with_capacity(comms.len());

        comms.iter().for_each(|comm| {
            let root = &comm.codeword_tree[comm.codeword_tree.len() - 1][0];
            roots.push(root);
        });

        transcript.write_commitments(roots).unwrap();

        // If this is a real batch commitment, also bind the vector-leaf Merkle
        // root at commit time. `batch_open` will later use this root to
        // authenticate one shared path per query across all committed codewords.
        if comms.len() > 1 {
            let batch_root = comms[0]
                .batch_root
                .as_ref()
                .expect("batch_commit must set batch_root for batched commitments");
            transcript.write_commitment(batch_root).unwrap();
        }

        Ok(comms)
    }

    fn batch_commit<'a>(
        pp: &Self::ProverParam,
        polys: impl IntoIterator<Item = &'a Self::Polynomial>,
    ) -> Result<Vec<Self::Commitment>, Error> {
        let polys_vec: Vec<&Self::Polynomial> = polys.into_iter().map(|poly| poly).collect();
        let gpu = super::quasar_gpu::current();

        if polys_vec.len() <= 1 {
            return polys_vec
                .par_iter()
                .map(|poly| super::quasar_gpu::inherit(&gpu, || Self::commit(pp, poly)))
                .collect::<Result<Vec<_>, _>>();
        }

        // Optimized batched commitment path.
        //
        // Each polynomial is still BaseFold-encoded independently, but we do
        // not build its ordinary Merkle tree. Instead, all codewords are
        // authenticated by one vector-leaf Merkle tree. This is the path used
        // by QABase's auxiliary commitments and removes the previous prover
        // overhead of constructing m ordinary trees plus one batch tree.
        let retain_message_cache = pp.num_vars < 28 || gpu.is_some();
        let mut comms: Vec<Self::Commitment> = polys_vec
            .par_iter()
            .map(|poly| {
                let mut comm = super::quasar_gpu::inherit(&gpu, || commit_without_individual_tree::<F, H>(pp, poly))?;
                if !retain_message_cache {
                    comm.bh_evals = Type1Polynomial { poly: Vec::new() };
                }
                Ok(comm)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let comm_refs = comms.iter().collect_vec();
        let batch_tree = merkelize_batch_codewords_from_refs::<F, H>(&comm_refs);
        let batch_root = batch_tree[batch_tree.len() - 1][0].clone();

        // Store the large batch tree only once, on the first commitment. For
        // compatibility with the existing PCS trait, each commitment also
        // exposes a root through `codeword_tree`; for batched commitments this
        // root is the vector-leaf batch root, not an individual codeword root.
        comms[0].batch_codeword_tree = batch_tree;
        for comm in comms.iter_mut() {
            comm.batch_root = Some(batch_root.clone());
            comm.codeword_tree = vec![vec![batch_root.clone()]];
        }

        Ok(comms)
    }

    fn open(
        pp: &Self::ProverParam,
        poly: &Self::Polynomial,
        comm: &Self::Commitment,
        point: &Point<F, Self::Polynomial>,
        eval: &F,
        transcript: &mut impl TranscriptWrite<Self::CommitmentChunk, F>,
    ) -> Result<(), Error> {
        Self::open_from_commitment(pp, comm, point, eval, transcript)
    }

    fn batch_open<'a>(
        pp: &Self::ProverParam,
        polys: impl IntoIterator<Item = &'a Self::Polynomial>,
        comms: impl IntoIterator<Item = &'a Self::Commitment>,
        points: &[Point<F, Self::Polynomial>],
        evals: &[Evaluation<F>],
        transcript: &mut impl TranscriptWrite<Self::CommitmentChunk, F>,
    ) -> Result<(), Error> {
        use std::env;

        let profile_start = Instant::now();
        let polys = polys.into_iter().collect_vec();
        let comms = comms.into_iter().collect_vec();
        if comms.is_empty() || comms.len() != polys.len() || evals.is_empty()
            || evals.iter().any(|claim| claim.poly() >= comms.len() || claim.point() >= points.len())
        {
            return Err(Error::InvalidPcsOpen("invalid BaseFold batch statement".into()));
        }

        validate_input("batch open", pp.num_vars, polys.clone(), points)?;
        for comm in &comms {
            transcript.write_commitment(&comm.as_ref());
        }

        // Re-absorb every batch-root group into the opening transcript.  A
        // QABase opening typically contains two commitment groups: the online
        // auxiliary witness commitments and the preprocessed public E_i
        // commitments.  Each group has its own vector-leaf Merkle root, so the
        // opening proof will authenticate one shared path per group and query.
        let batch_groups = collect_batch_groups::<F, H>(&comms);
        for (_, root) in batch_groups.iter() {
            if let Some(root) = root {
                transcript.write_commitment(root).unwrap();
            }
        }

        let ell = evals.len().next_power_of_two().ilog2() as usize;
        let t = transcript.squeeze_challenges(ell);

        let eq_xt = MultilinearPolynomial::eq_xy(&t);
        let gpu_terms = if super::quasar_gpu::enabled::<F>() {
            Some(evals.iter().zip(eq_xt.evals()).map(|(e,w)| (e.poly(),e.point(),*w)).collect::<Vec<_>>())
        } else { None };
        let gpu_merged = gpu_terms.as_ref().and_then(|terms| super::quasar_gpu::merge_polynomials(&polys, points.len(), terms));
        let merged_polys = if let Some(merged) = gpu_merged {
            merged.into_iter().map(|poly| (F::ONE,Cow::Owned(poly))).collect_vec()
        } else { evals.iter().zip(eq_xt.evals().iter()).fold(
            vec![(F::ONE, Cow::<MultilinearPolynomial<_>>::default()); points.len()],
            |mut merged_polys, (eval, eq_xt_i)| {
                if merged_polys[eval.point()].1.is_zero() {
                    merged_polys[eval.point()] = (*eq_xt_i, Cow::Borrowed(polys[eval.poly()]));
                } else {
                    let coeff = merged_polys[eval.point()].0;
                    if coeff != F::ONE {
                        merged_polys[eval.point()].0 = F::ONE;
                        *merged_polys[eval.point()].1.to_mut() *= &coeff;
                    }
                    *merged_polys[eval.point()].1.to_mut() += (eq_xt_i, polys[eval.poly()]);
                }
                merged_polys
            },
        ) };

        let unique_merged_polys = merged_polys
            .iter()
            .unique_by(|(_, poly)| addr_of!(*poly.deref()))
            .collect_vec();
        let unique_merged_poly_indices = unique_merged_polys
            .iter()
            .enumerate()
            .map(|(idx, (_, poly))| (addr_of!(*poly.deref()), idx))
            .collect::<HashMap<_, _>>();
        let expression = merged_polys
            .iter()
            .enumerate()
            .map(|(idx, (scalar, poly))| {
                let poly = unique_merged_poly_indices[&addr_of!(*poly.deref())];
                Expression::<F>::eq_xy(idx)
                    * Expression::Polynomial(Query::new(poly, Rotation::cur()))
                    * scalar
            })
            .sum();
        let virtual_poly = VirtualPolynomial::new(
            &expression,
            unique_merged_polys.iter().map(|(_, poly)| poly.deref()),
            &[],
            points,
        );
        let tilde_gs_sum =
            inner_product(evals.iter().map(Evaluation::value), &eq_xt[..evals.len()]);
        let merge_time = profile_start.elapsed();
        let now = Instant::now();
        let (challenges, _) =
            SumCheck::prove(&(), pp.num_vars, virtual_poly, tilde_gs_sum, transcript)?;
        let sumcheck_time = now.elapsed();
        drop(merged_polys);
        let stage = Instant::now();

        // Fix each source evaluation at the sumcheck point before independently
        // batching the authenticated source words. This separates the two
        // reductions and lets mutual correlated agreement apply to every source.
        let source_evals = if pp.num_vars >= 26 && polys.len() >= 8 {
            let weights = MultilinearPolynomial::eq_xy(&challenges);
            polys.iter().map(|poly| {
                poly.evals().par_iter().zip(weights.evals()).map(|(&value, &weight)| value * weight).sum()
            }).collect::<Vec<_>>()
        } else {
            polys.par_iter().map(|poly| poly.evaluate(&challenges)).collect::<Vec<_>>()
        };
        transcript.write_field_elements(&source_evals)?;
        let scalars = std::iter::once(F::ONE)
            .chain(transcript.squeeze_challenges(comms.len()-1))
            .collect::<Vec<_>>();
        let combined_eval = inner_product(&scalars, &source_evals);
        let combine = |tables: &[&[F]]| {
            super::quasar_gpu::linear_combination(tables, &scalars).unwrap_or_else(|| {
                (0..tables[0].len()).into_par_iter()
                    .map(|i| tables.iter().zip(&scalars).map(|(table, scalar)| table[i] * *scalar).sum())
                    .collect::<Vec<F>>()
            })
        };
        let codewords = comms.iter().map(|comm| comm.codeword.poly.as_slice()).collect_vec();
        let combined_message = if comms.iter().any(|comm| comm.bh_evals.poly.is_empty()) {
            // Large batch openings receive the source polynomials explicitly.
            // Combine them in their original order before reversing one buffer.
            let messages = polys.iter().map(|poly| poly.evals()).collect_vec();
            let messages = combine(&messages);
            let shift = usize::BITS - messages.len().trailing_zeros();
            (0..messages.len()).into_par_iter().map(|i| messages[i.reverse_bits() >> shift]).collect()
        } else {
            let messages = comms.iter().map(|comm| comm.bh_evals.poly.as_slice()).collect_vec();
            combine(&messages)
        };
        let comm = BasefoldCommitment::<F, H> {
            codeword: Type1Polynomial { poly: combine(&codewords) },
            bh_evals: Type1Polynomial { poly: combined_message },
            ..Default::default()
        };
        let point = challenges.iter().rev().copied().collect_vec();
        let prepare_time = stage.elapsed();

        let stage = Instant::now();
        let mut fold_timing = FoldStageTiming::default();
        let (trees, sum_check_oracles, mut oracles, bh_evals, eq, eval) = commit_phase(
            &point,
            &comm,
            transcript,
            pp.num_vars,
            pp.num_rounds,
            &pp.table_w_weights,
            pp.code_type.clone(),
            pp.log_rate,
            &mut fold_timing,
        );
        if eval != combined_eval {
            return Err(Error::InvalidPcsOpen("BaseFold batch combined evaluation mismatch".into()));
        }
        let commit_time = stage.elapsed();
        let stage = Instant::now();

        if pp.num_rounds < pp.num_vars {
            transcript.write_field_elements(&bh_evals.poly);
            transcript.write_field_elements(&eq.poly);
        }

        use crate::util::merkle_multiproof as mp;
        transcript.write_field_element(&eval)?;
        transcript.write_field_elements(&oracles.last().unwrap().poly)?;
        let query_challenges = transcript.squeeze_challenges(pp.num_verifier_queries);
        let queries_usize = basefold_query_indices(&query_challenges, 1 << (pp.num_vars + pp.log_rate));

        // Each source stack transmits each queried sibling-pair once, followed
        // by one shared authentication frontier. Public roots are never resent.
        let mut merkle_open = Duration::ZERO;
        let source_leaves = mp::indices(queries_usize.iter().map(|q| q >> 1));
        for (indices, _) in &batch_groups {
            for &leaf in &source_leaves {
                for &index in indices {
                    transcript.write_field_elements(&comms[index].codeword.poly[2*leaf..2*leaf+2])?;
                }
            }
            let start = Instant::now();
            let first = &comms[indices[0]];
            let tree = if indices.len() == 1 {
                Cow::Borrowed(&first.codeword_tree)
            } else if !first.batch_codeword_tree.is_empty() {
                Cow::Borrowed(&first.batch_codeword_tree)
            } else {
                let refs = indices.iter().map(|&i| comms[i]).collect_vec();
                Cow::Owned(merkelize_batch_codewords_from_refs::<F,H>(&refs))
            };
            mp::write::<F,H>(tree.as_ref(), &source_leaves, transcript)?;
            merkle_open += start.elapsed();
        }
        // Round zero is a virtual linear combination of authenticated sources.
        // The final oracle is already sent in full. Neither needs another path.
        for round in 1..pp.num_rounds {
            let leaves = mp::indices(queries_usize.iter().map(|q| q >> (round+1)));
            for &leaf in &leaves {
                transcript.write_field_elements(&oracles[round-1].poly[2*leaf..2*leaf+2])?;
            }
            let start = Instant::now();
            mp::write::<F,H>(&trees[round-1], &leaves, transcript)?;
            merkle_open += start.elapsed();
        }

        if env::var_os("QUASAR_PROFILE_OPEN").is_some() {
            let ms = |d: Duration| d.as_secs_f64()*1e3;
            println!("BASEFOLD_PROFILE {{\"batch_sumcheck_ms\":{:.6},\"fold_sumcheck_ms\":{:.6},\"fold_merkle_build_ms\":{:.6},\"merkle_open_ms\":{:.6}}}",
                     ms(sumcheck_time), ms(fold_timing.sumcheck), ms(fold_timing.merkle), ms(merkle_open));
            println!("BaseFold open profile merge={:?} sumcheck={:?} prepare={:?} commit={:?} queries={:?}", merge_time, sumcheck_time, prepare_time, commit_time, stage.elapsed());
        }
        Ok(())
    }

    fn read_commitments(
        _: &Self::VerifierParam,
        num_polys: usize,
        transcript: &mut impl TranscriptRead<Self::CommitmentChunk, F>,
    ) -> Result<Vec<Self::Commitment>, Error> {
        let roots = transcript.read_commitments(num_polys).unwrap();

        let mut comms = roots
            .iter()
            .map(|r| BasefoldCommitment::from_root(r.clone()))
            .collect_vec();

        // `batch_commit_and_write` writes one additional vector-leaf batch root
        // when more than one BaseFold polynomial is committed together.
        if num_polys > 1 {
            let batch_root = transcript.read_commitment().unwrap();
            for comm in comms.iter_mut() {
                comm.batch_root = Some(batch_root.clone());
            }
        }

        Ok(comms)
    }

    fn verify(
        vp: &Self::VerifierParam,
        comm: &Self::Commitment,
        point: &Point<F, Self::Polynomial>,
        eval: &F,
        transcript: &mut impl TranscriptRead<Self::CommitmentChunk, F>,
    ) -> Result<(), Error> {
        if point.len() != vp.num_vars {
            return Err(Error::InvalidPcsOpen("BaseFold point dimension".into()));
        }
        let native_point = point.iter().rev().copied().collect_vec();
        let point = &native_point;
        let field_size = F::NUM_BITS as usize;
        let n = (1 << (vp.num_vars + vp.log_rate));
        //read first $(num_var - 1) commitments

        let mut fold_challenges: Vec<F> = Vec::with_capacity(vp.num_vars);
        let mut size = 0;
        let mut roots = Vec::new();
        let mut sum_check_oracles = Vec::new();
        for i in 0..vp.num_rounds {
            roots.push(transcript.read_commitment().unwrap());
            sum_check_oracles.push(transcript.read_field_elements(3).unwrap());
            fold_challenges.push(transcript.squeeze_challenge());
        }
        sum_check_oracles.push(transcript.read_field_elements(3).unwrap());
        if roots.first() != comm.codeword_tree.last().and_then(|row| row.first()) {
            return Err(Error::InvalidPcsOpen("BaseFold original commitment binding".into()));
        }

        size = size + field_size * (3 * (vp.num_rounds + 1));
        //read eval

        let proof_eval = transcript.read_field_element()?;
        if proof_eval != *eval {
            return Err(Error::InvalidPcsOpen("BaseFold public evaluation binding".into()));
        }
        let eval = &proof_eval;

        let mut bh_evals = Vec::new();
        let mut eq = Vec::new();
        if vp.num_rounds < vp.num_vars {
            bh_evals = transcript
                .read_field_elements(1 << (vp.num_vars - vp.num_rounds))
                .unwrap();
            eq = transcript
                .read_field_elements(1 << (vp.num_vars - vp.num_rounds))
                .unwrap();
            size = size + field_size * (bh_evals.len() + eq.len());
        }

        //read final oracle
        let mut final_oracle = transcript
            .read_field_elements(1 << (vp.num_vars - vp.num_rounds + vp.log_rate))
            .unwrap();
        let query_challenges = transcript.squeeze_challenges(vp.num_verifier_queries);

        size = size + field_size * final_oracle.len();
        //read query paths
        let num_queries = vp.num_verifier_queries * 2 * (vp.num_rounds + 1);

        let query_values: Vec<Vec<[F;2]>> = if vp.multiproof {
            let indices=basefold_query_indices(&query_challenges,n);
            let mut values=vec![vec![[F::ZERO;2];vp.num_rounds+1];vp.num_verifier_queries];
            for round in 0..vp.num_rounds {
                let leaves=crate::util::merkle_multiproof::indices(indices.iter().map(|q| q >> (round+1)));
                let raw=transcript.read_field_elements(2*leaves.len())?;
                for (qi,&index) in indices.iter().enumerate() {
                    let position=leaves.binary_search(&(index >> (round+1))).unwrap();
                    values[qi][round]=[raw[2*position],raw[2*position+1]];
                }
            }
            for (qi,&index) in indices.iter().enumerate() {
                let i=(index >> vp.num_rounds)&!1;
                values[qi][vp.num_rounds]=[final_oracle[i],final_oracle[i+1]];
            }
            values
        } else {
            let all_qs=transcript.read_field_elements(num_queries)?;
            size += (num_queries-2)*field_size;
            all_qs.chunks_exact((vp.num_rounds+1)*2)
                .map(|row| row.chunks_exact(2).map(|p| [p[0],p[1]]).collect()).collect()
        };
        let queries = query_values.iter().map(|q| q.iter().map(|pair| pair.as_slice()).collect_vec()).collect_vec();

        assert_eq!(queries.len(), vp.num_verifier_queries);
        // The last query pair must come from the same clear terminal oracle
        // that is checked against the RS encoding below.
        for (q, values) in basefold_query_indices(&query_challenges, n).iter().zip(&queries) {
            let index = (q >> vp.num_rounds) & !1;
            if values[vp.num_rounds] != &final_oracle[index..index + 2] {
                return Err(Error::InvalidPcsOpen("BaseFold terminal query binding".into()));
            }
        }

        //read merkle paths

        let mut query_merkle_paths: Vec<Vec<Vec<Vec<Output<H>>>>> =
            Vec::with_capacity(vp.num_verifier_queries);
        let query_merkle_paths: Vec<Vec<Vec<Vec<Output<H>>>>> = if vp.multiproof {
            let indices = basefold_query_indices(&query_challenges, n);
            for round in 0..vp.num_rounds {
                let mut leaves = std::collections::BTreeMap::new();
                for (&index, pairs) in indices.iter().zip(&queries) {
                    let leaf_index = index >> (round + 1);
                    let hash = if round == 0 {
                        base_field_leaf::<H,F>(pairs[round],if vp.code_type.contains("m127") {16} else {8})?
                    } else if H::HYPERFOLD_MERKLE {
                        base_field_leaf::<H,F>(pairs[round], F::Repr::default().as_ref().len())?
                    } else {
                        crate::util::merkle_multiproof::hash_fields::<F,H>(pairs[round].iter().copied())
                    };
                    if let Some(previous) = leaves.insert(leaf_index, hash.clone()) {
                        if previous != hash { return Err(Error::InvalidPcsOpen("inconsistent duplicate Merkle leaf".into())); }
                    }
                }
                crate::util::merkle_multiproof::read::<F,H>(
                    &roots[round], n >> (round+1), leaves.into_iter().collect(), transcript,
                )?;
            }
            Vec::new()
        } else { (0..vp.num_verifier_queries)
            .into_iter()
            .map(|i| {
                let mut merkle_paths: Vec<Vec<Vec<Output<H>>>> =
                    Vec::with_capacity(vp.num_rounds + 1);
                for round in 0..(vp.num_rounds + 1) {
                    let mut merkle_path: Vec<Output<H>> = transcript
                        .read_commitments(2 * (vp.num_vars - round + vp.log_rate - 1))
                        .unwrap();
                    size = size + 256 * (2 * (vp.num_vars - round + vp.log_rate - 1));

                    let chunked_path: Vec<Vec<Output<H>>> =
                        merkle_path.chunks(2).map(|c| c.to_vec()).collect_vec();

                    merkle_paths.push(chunked_path);
                }
                merkle_paths
            })
            .collect() };

        verifier_query_phase::<F, H>(
            &query_challenges,
            &query_merkle_paths,
            &sum_check_oracles,
            &fold_challenges,
            &queries,
            vp.num_rounds,
            vp.num_vars,
            vp.log_rate,
            &roots,
            vp.rng.clone(),
            &eval,
            &vp.code_type,
            vp.code_type.starts_with("random_explicit").then_some(vp.table_w_weights.as_ref()), vp.multiproof,
        );
        let mut next_oracle = Type1Polynomial { poly: final_oracle };
        let mut bh_evals = Type1Polynomial { poly: bh_evals };
        let mut eq = Type1Polynomial { poly: eq };
        if (!vp.rs_basecode) {
            virtual_open(
                vp.num_vars,
                vp.num_rounds,
                &mut eq,
                &mut bh_evals,
                &mut next_oracle,
                point,
                &mut fold_challenges,
                &vp.table_w_weights,
                &mut sum_check_oracles,
                vp.log_rate,
                vp.code_type.clone(),
            );
        } else {
            check_rs_sumcheck_endpoint(point, &fold_challenges, &bh_evals, &eq, &sum_check_oracles)?;
            one_level_reverse_interp_hc(&mut bh_evals);
            reverse_index_bits_in_place(&mut bh_evals.poly); //convert to type2
            let new_coeffs = if vp.code_type.ends_with("_evals") {
                Type2Polynomial { poly: bh_evals.poly }
            } else {
                interpolate_over_boolean_hypercube_with_copy(&Type2Polynomial { poly: bh_evals.poly }).0
            };

            let rs = if !vp.qa_diagonal.is_empty() { encode_qa_base(&new_coeffs,&vp.qa_diagonal) } else if vp.code_type.starts_with("random_explicit_fft_gold") { encode_rs_gold_fft(
                &new_coeffs, 1 << vp.log_rate, 1 << (vp.num_vars - vp.num_rounds),
            ) } else { encode_rs_basecode(
                &new_coeffs,
                1 << vp.log_rate,
                1 << (vp.num_vars - vp.num_rounds),
            ) };

            reverse_index_bits_in_place(&mut next_oracle.poly); //convert to type2
            assert_eq!(
                rs,
                Type2Polynomial {
                    poly: next_oracle.poly
                }
            );
        }
        Ok(())
    }

    fn batch_verify<'a>(
        vp: &Self::VerifierParam,
        comms: impl IntoIterator<Item = &'a Self::Commitment>,
        points: &[Point<F, Self::Polynomial>],
        evals: &[Evaluation<F>],
        transcript: &mut impl TranscriptRead<Self::CommitmentChunk, F>,
    ) -> Result<(), Error> {
        use std::env;
        println!("VERIFY");

        let comms = comms.into_iter().collect_vec();
        if comms.is_empty() || evals.is_empty()
            || evals.iter().any(|claim| claim.poly() >= comms.len() || claim.point() >= points.len())
        {
            return Err(Error::InvalidPcsOpen("invalid BaseFold batch statement".into()));
        }
        validate_input("batch verify", vp.num_vars, [], points)?;
        let opening_roots = transcript.read_commitments(comms.len()).unwrap();
        for (root, comm) in opening_roots.iter().zip(comms.iter()) {
            let expected_root = &comm.codeword_tree[comm.codeword_tree.len() - 1][0];
            assert_eq!(root, expected_root, "BaseFold batch opening root mismatch");
        }

        let batch_groups = collect_batch_groups::<F, H>(&comms);
        for (_, expected_root) in batch_groups.iter() {
            if let Some(expected_root) = expected_root {
                let batch_root = transcript.read_commitment().unwrap();
                assert_eq!(&batch_root, expected_root, "BaseFold batch root mismatch");
            }
        }

        let ell = evals.len().next_power_of_two().ilog2() as usize;

        let t = transcript.squeeze_challenges(ell);

        let eq_xt = MultilinearPolynomial::eq_xy(&t);
        let tilde_gs_sum =
            inner_product(evals.iter().map(Evaluation::value), &eq_xt[..evals.len()]);

        let (g_prime_eval, verify_point) =
            SumCheck::verify(&(), vp.num_vars, 2, tilde_gs_sum, transcript)?;
        let native_point = verify_point.iter().rev().copied().collect_vec();

        let source_evals = transcript.read_field_elements(comms.len())?;
        let eq_xy_evals = points.iter().map(|point| eq_xy_eval(&verify_point, point)).collect_vec();
        let expected = evals.iter().zip(eq_xt.evals())
            .map(|(claim, weight)| source_evals[claim.poly()] * eq_xy_evals[claim.point()] * *weight)
            .sum::<F>();
        if expected != g_prime_eval {
            return Err(Error::InvalidPcsOpen("BaseFold batch reduction evaluation mismatch".into()));
        }
        let scalars = std::iter::once(F::ONE)
            .chain(transcript.squeeze_challenges(comms.len()-1))
            .collect::<Vec<_>>();
        let combined_eval = inner_product(&scalars, &source_evals);

        //start of verify
        let n = (1 << (vp.num_vars + vp.log_rate));
        //read first $(num_var - 1) commitments
        let mut roots: Vec<Output<H>> = Vec::with_capacity(vp.num_rounds + 1);
        let mut fold_challenges: Vec<F> = Vec::with_capacity(vp.num_rounds);
        let mut sum_check_oracles = Vec::new();

        for i in 0..vp.num_rounds {
            roots.push(transcript.read_commitment().unwrap());
            sum_check_oracles.push(transcript.read_field_elements(3).unwrap());
            fold_challenges.push(transcript.squeeze_challenge());
        }

        sum_check_oracles.push(transcript.read_field_elements(3).unwrap());
        let mut bh_evals = Vec::new();
        let mut eq = Vec::new();
        if vp.num_rounds < vp.num_vars {
            bh_evals = transcript
                .read_field_elements(1 << (vp.num_vars - vp.num_rounds))
                .unwrap();
            eq = transcript
                .read_field_elements(1 << (vp.num_vars - vp.num_rounds))
                .unwrap();
        }


        use crate::util::merkle_multiproof as mp;
        let eval = transcript.read_field_element()?;
        if eval != combined_eval {
            return Err(Error::InvalidPcsOpen(
                "BaseFold batch reduction evaluation mismatch".into(),
            ));
        }
        let final_oracle = transcript.read_field_elements(
            1 << (vp.num_vars - vp.num_rounds + vp.log_rate))?;
        let query_challenges = transcript.squeeze_challenges(vp.num_verifier_queries);
        let queries_usize = basefold_query_indices(&query_challenges, n);
        let leaves = mp::indices(queries_usize.iter().map(|q| q >> 1));
        let mut ind_queries = vec![vec![vec![F::ZERO;2];comms.len()];queries_usize.len()];
        for (indices, group_root) in &batch_groups {
            let mut columns = Vec::with_capacity(leaves.len());
            let mut hashes = Vec::with_capacity(leaves.len());
            for &leaf in &leaves {
                let values = transcript.read_field_elements(2*indices.len())?;
                hashes.push((leaf, mp::hash_fields::<F,H>(values.iter().copied())));
                columns.push(values);
            }
            let expected_root = group_root.as_ref().unwrap_or_else(||
                &comms[indices[0]].codeword_tree.last().unwrap()[0]);
            mp::read::<F,H>(expected_root, n >> 1, hashes, transcript)?;
            for (qi, query) in queries_usize.iter().enumerate() {
                let values = &columns[leaves.binary_search(&(query >> 1)).unwrap()];
                for (j,&index) in indices.iter().enumerate() {
                    ind_queries[qi][index].copy_from_slice(&values[2*j..2*j+2]);
                }
            }
        }
        let mut query_values = vec![vec![vec![F::ZERO;2];vp.num_rounds+1];queries_usize.len()];
        for qi in 0..queries_usize.len() {
            for (pair, scalar) in ind_queries[qi].iter().zip(&scalars) {
                for side in 0..2 {
                    query_values[qi][0][side] += *scalar * pair[side];
                }
            }
        }
        for round in 1..vp.num_rounds {
            let leaves = mp::indices(queries_usize.iter().map(|q| q >> (round+1)));
            let mut columns = Vec::with_capacity(leaves.len());
            let mut hashes = Vec::with_capacity(leaves.len());
            for &leaf in &leaves {
                let values = transcript.read_field_elements(2)?;
                hashes.push((leaf, mp::hash_fields::<F,H>(values.iter().copied())));
                columns.push(values);
            }
            mp::read::<F,H>(&roots[round], n >> (round+1), hashes, transcript)?;
            for (qi,q) in queries_usize.iter().enumerate() {
                query_values[qi][round].copy_from_slice(
                    &columns[leaves.binary_search(&(q >> (round+1))).unwrap()]);
            }
        }
        for (qi,q) in queries_usize.iter().enumerate() {
            let index = (q >> vp.num_rounds) & !1;
            query_values[qi][vp.num_rounds].copy_from_slice(&final_oracle[index..index+2]);
        }
        let queries = query_values.iter().map(|rounds|
            rounds.iter().map(|pair| pair.as_slice()).collect_vec()).collect_vec();
        // All real oracle paths are already checked above. The unchanged
        // arithmetic verifier still checks every sampled folding chain and
        // every sumcheck endpoint, including the fully transmitted final oracle.
        let no_paths = vec![Vec::new();vp.num_verifier_queries];
        verifier_query_phase::<F,H>(
            &query_challenges, &no_paths, &sum_check_oracles, &fold_challenges,
            &queries, vp.num_rounds, vp.num_vars, vp.log_rate, &roots,
            vp.rng.clone(), &eval, &vp.code_type,
            (vp.code_type == "random_explicit").then_some(vp.table_w_weights.as_ref()), true,
        );

        let mut next_oracle = Type1Polynomial { poly: final_oracle };
        let mut bh_evals = Type1Polynomial { poly: bh_evals };
        let mut eq = Type1Polynomial { poly: eq };
        if (!vp.rs_basecode) {
            virtual_open(
                vp.num_vars,
                vp.num_rounds,
                &mut eq,
                &mut bh_evals,
                &mut next_oracle,
                &native_point,
                &mut fold_challenges,
                &vp.table_w_weights,
                &mut sum_check_oracles,
                vp.log_rate,
                vp.code_type.clone(),
            );
        } else {
            check_rs_sumcheck_endpoint(
                &native_point,
                &fold_challenges,
                &bh_evals,
                &eq,
                &sum_check_oracles,
            )?;
            one_level_reverse_interp_hc(&mut bh_evals);
            reverse_index_bits_in_place(&mut bh_evals.poly); //convert to type2
            let (mut new_coeffs, _) =
                interpolate_over_boolean_hypercube_with_copy(&Type2Polynomial {
                    poly: bh_evals.poly,
                });

            let rs = encode_rs_basecode(
                &new_coeffs,
                1 << vp.log_rate,
                1 << (vp.num_vars - vp.num_rounds),
            );
            reverse_index_bits_in_place(&mut next_oracle.poly); //convert to type2
            assert_eq!(
                rs,
                Type2Polynomial {
                    poly: next_oracle.poly
                }
            );
        }
        Ok(())
    }
}

#[test]
fn time_rs_code() {
    use blake2::Blake2s256;
    use rand::rngs::OsRng;

    let mut rng = OsRng;
    let mut poly = MultilinearPolynomial::rand(20, OsRng);
    let mut t_rng = ChaCha8Rng::from_entropy();

    let rate = 2;
    let now = Instant::now();
    let evals = encode_rs_basecode::<Mersenne61>(
        &Type2Polynomial {
            poly: poly.evals().to_vec(),
        },
        2,
        64,
    );
}
/// Encode evaluation-basis lanes with H_2 = [[1,1],[1,2]], then arrange
/// sibling pairs in the existing BaseFold query layout.
fn encode_gold_evaluation_basis<F: PcsField>(mut values: Type2Polynomial<F>, log_chunk: usize, table: &[Vec<F>]) -> Type1Polynomial<F> {
    let mut chunk_size=1usize << log_chunk;
    for level in log_chunk..log2_strict(values.poly.len()) {
        let weights=&table[level];
        chunk_size *= 2;
        values.poly.par_chunks_mut(chunk_size).for_each(|chunk| {
            let (lo,hi)=chunk.split_at_mut(chunk_size/2);
            if lo.len() >= 4096 {
                lo.par_iter_mut().zip(hi.par_iter_mut()).zip(weights.par_iter()).for_each(|((a,b),t)| {
                    let y=*b * *t; let x=*a+y; *a=x; *b=x+y;
                });
            } else {
                for ((a,b),t) in lo.iter_mut().zip(hi).zip(weights) {
                    let y=*b * *t; let x=*a+y; *a=x; *b=x+y;
                }
            }
        });
    }
    let bits=values.poly.len().trailing_zeros();
    let result=(0..values.poly.len()).into_par_iter()
        .map(|i| values.poly[i.reverse_bits() >> (usize::BITS-bits)]).collect();
    Type1Polynomial { poly: result }
}

/// Coefficient-form RS over a Goldilocks roots-of-unity domain. The same
/// transform works after scalar extension because 7 belongs to the base field.
fn encode_rs_gold_fft<F: PcsField>(poly: &Type2Polynomial<F>, rate: usize, message_size: usize) -> Type2Polynomial<F> {
    let n = message_size * rate;
    let (indices, twiddles) = gold_fft_schedule::<F>(n, message_size);
    let mut out = vec![F::ZERO; poly.poly.len() * rate];
    out.par_chunks_exact_mut(n)
        .zip(poly.poly.par_chunks_exact(message_size))
        .for_each(|(dst, src)| gold_fft_block(src, dst, &indices, &twiddles));
    Type2Polynomial { poly: out }
}

fn gold_fft_schedule<F: PcsField>(n: usize, message_size: usize) -> (Vec<usize>, Vec<Vec<F>>) {
    assert!(n.is_power_of_two() && n <= (1usize << 32));
    let root = F::from(7).pow_vartime([((18446744069414584321u128 - 1) / n as u128) as u64]);
    let bits = n.trailing_zeros();
    let indices = (0..message_size)
        .map(|i| i.reverse_bits().wrapping_shr(usize::BITS - bits))
        .collect();
    let mut twiddles = Vec::with_capacity(bits as usize);
    let mut width = 1;
    while width < n {
        let step = root.pow_vartime([(n / (2 * width)) as u64]);
        let mut power = F::ONE;
        twiddles.push((0..width).map(|_| {
            let value = power;
            power *= step;
            value
        }).collect());
        width *= 2;
    }
    (indices, twiddles)
}

fn gold_fft_block<F: PcsField>(src: &[F], dst: &mut [F], indices: &[usize], twiddles: &[Vec<F>]) {
    dst.fill(F::ZERO);
    for (&index, &value) in indices.iter().zip(src) {
        dst[index] = value;
    }
    for powers in twiddles {
        let half = powers.len();
        for chunk in dst.chunks_exact_mut(2 * half) {
            let (lo, hi) = chunk.split_at_mut(half);
            for ((a, b), w) in lo.iter_mut().zip(hi).zip(powers) {
                let x = *a;
                let y = *b * *w;
                *a = x + y;
                *b = x - y;
            }
        }
    }
}

// Systematic QA units: (m, H diag(a / n) H m), over either the
// base field or its extension. The same base-field diagonal is embedded in the verifier.
fn sample_qa_diagonal<F: PcsField>(n:usize, mut rng:impl RngCore)->Vec<F> {
    let scale=Option::<F>::from(F::from(n as u64).invert()).unwrap();
    (0..n).map(|_| loop { let a=F::random(&mut rng); if a != F::ZERO { break a*scale; } }).collect()
}
fn qa_wht<F: PcsField>(v:&mut [F]) {
    let mut half=1; while half<v.len() { for chunk in v.chunks_exact_mut(2*half) {
        let (a,b)=chunk.split_at_mut(half); for (x,y) in a.iter_mut().zip(b) { let (u,v)=(*x,*y); *x=u+v; *y=u-v; }
    } half*=2; }
}
fn encode_qa_base<F: PcsField>(poly:&Type2Polynomial<F>,diagonal:&[F])->Type2Polynomial<F> {
    let n=diagonal.len(); assert!(n.is_power_of_two());
    let mut out=vec![F::ZERO;poly.poly.len()*2];
    out.par_chunks_exact_mut(2*n).zip(poly.poly.par_chunks_exact(n)).for_each(|(target,msg)| {
        let (systematic,parity)=target.split_at_mut(n); systematic.copy_from_slice(msg); parity.copy_from_slice(msg);
        qa_wht(parity); for (x,d) in parity.iter_mut().zip(diagonal) { *x *= *d; } qa_wht(parity);
    }); Type2Polynomial {poly:out}
}

fn encode_rs_basecode<F: PcsField>(
    poly: &Type2Polynomial<F>,
    rate: usize,
    message_size: usize,
) -> Type2Polynomial<F> {
    let domain: Vec<F> = steps(F::ONE).take(message_size * rate).collect();
    let mut result = vec![F::ZERO; poly.poly.len() * rate];
    result.par_chunks_exact_mut(message_size * rate)
        .zip(poly.poly.par_chunks_exact(message_size))
        .for_each(|(target, chunk)| {
            for (dst, x) in target.iter_mut().zip(&domain) {
                *dst = horner(chunk, x);
            }
        });
    Type2Polynomial { poly: result }
}

fn encode_repetition_basecode<F: PcsField>(
    poly: &Type2Polynomial<F>,
    rate: usize,
) -> Vec<Type2Polynomial<F>> {
    let mut base_codewords = Vec::new();
    for c in &poly.poly {
        let mut rep_code = Vec::new();
        for i in 0..rate {
            rep_code.push(*c);
        }
        base_codewords.push(Type2Polynomial { poly: rep_code });
    }
    return base_codewords;
}
//this function assumes all codewords in base_codeword has equivalent length
pub fn evaluate_over_foldable_domain_generic_basecode<F: PcsField>(
    base_message_length: usize,
    num_coeffs: usize,
    log_rate: usize,
    mut base_codewords: Type2Polynomial<F>,
    table: &Vec<Vec<F>>,
) -> Type1Polynomial<F> {
    let k = num_coeffs;
    let logk = log2_strict(k);
    let cl = 1 << (logk + log_rate);

    let rate = 1 << log_rate;
    let base_log_k = log2_strict(base_message_length);

    //iterate over array, replacing even indices with (evals[i] - evals[(i+1)])
    let mut chunk_size = 1 << base_log_k; //block length of the base code
    for i in base_log_k..logk {
        let level = &table[i + log_rate];
        chunk_size = chunk_size << 1;
        assert_eq!(level.len(), chunk_size >> 1);
        <Vec<F> as AsMut<[F]>>::as_mut(&mut base_codewords.poly)
            .par_chunks_mut(chunk_size)
            .for_each(|chunk| {
                let half_chunk = chunk_size >> 1;
                let (lo, hi) = chunk.split_at_mut(half_chunk);
                if half_chunk >= 4096 {
                    lo.par_iter_mut().zip(hi.par_iter_mut()).zip(level.par_iter())
                        .for_each(|((a,b),w)| { let x=*a; let y=*b * *w; *a=x+y; *b=x-y; });
                } else {
                    for ((a,b),w) in lo.iter_mut().zip(hi).zip(level) {
                        let x=*a; let y=*b * *w; *a=x+y; *b=x-y;
                    }
                }
            });
    }
    reverse_index_bits_in_place(&mut base_codewords.poly);
    Type1Polynomial {
        poly: base_codewords.poly,
    }
}

pub fn evaluate_over_foldable_domain<F: PcsField>(
    log_rate: usize,
    mut coeffs: Type2Polynomial<F>,
    table: &Vec<Vec<F>>,
    code_type: String,
) -> Type1Polynomial<F> {
    if let Some(poly) = super::quasar_gpu::encode(&coeffs.poly, table, log_rate, &code_type) {
        return Type1Polynomial { poly };
    }
    //iterate over array, replacing even indices with (evals[i] - evals[(i+1)])
    let k = coeffs.poly.len();
    let logk = log2_strict(k);
    let cl = 1 << (logk + log_rate);
    let rate = 1 << log_rate;
    let subspace = BinarySubspace::<F>::with_dim(log_rate + logk + 1)
        .ok()
        .unwrap();
    let twiddle_accesses = OnTheFlyTwiddleAccess::generate(&subspace).ok().unwrap();
    let mut coeffs_with_rep = vec![F::ZERO; cl];

    //base code - in this case is the repetition code

    for i in 0..k {
        for j in 0..rate {
            coeffs_with_rep[i * rate + j] = coeffs.poly[i];
        }
    }

    let mut chunk_size = rate; //block length of the base code
    for i in 0..logk {
        let level = &table[i + log_rate];
        chunk_size = chunk_size << 1;
        assert_eq!(level.len(), chunk_size >> 1);
        <Vec<F> as AsMut<[F]>>::as_mut(&mut coeffs_with_rep)
            .par_chunks_mut(chunk_size)
            .for_each(|chunk| {
                let half_chunk = chunk_size >> 1;
                for j in half_chunk..chunk_size {
                    let rhs = chunk[j] * level[j - half_chunk];
                    let mut lhs = F::ZERO;
                    if code_type == "binary_rs".to_string() {
                        lhs = chunk[j]
                            * twiddle_accesses[logk - i - 1]
                                .get_odd_from_even(level[j - half_chunk]);
                    } else {
                        lhs = -rhs;
                    }
                    chunk[j] = chunk[j - half_chunk] + lhs;
                    chunk[j - half_chunk] = chunk[j - half_chunk] + rhs;
                }
            });
    }
    reverse_index_bits_in_place(&mut coeffs_with_rep);
    Type1Polynomial {
        poly: coeffs_with_rep,
    }
}

pub fn evaluate_over_foldable_domain_2<F: PcsField>(
    log_chunk_size: usize,
    log_rate: usize,
    mut coeffs: Type2Polynomial<F>,
    table: &Vec<Vec<F>>,
) -> Type1Polynomial<F> {
    //iterate over array, replacing even indices with (evals[i] - evals[(i+1)])
    let mut chunk_size = 1 << log_chunk_size;
    let levels = log2_strict(coeffs.poly.len()) - log_chunk_size;

    for i in 0..levels {
        let level = &table[i + log_chunk_size];
        chunk_size = chunk_size << 1;
        assert_eq!(level.len(), chunk_size >> 1);
        <Vec<F> as AsMut<[F]>>::as_mut(&mut coeffs.poly)
            .par_chunks_mut(chunk_size)
            .for_each(|chunk| {
                let half_chunk = chunk_size >> 1;
                let (lo, hi) = chunk.split_at_mut(half_chunk);
                if half_chunk >= 4096 {
                    lo.par_iter_mut().zip(hi.par_iter_mut()).zip(level.par_iter())
                        .for_each(|((a,b),w)| { let x=*a; let y=*b * *w; *a=x+y; *b=x-y; });
                } else {
                    for ((a,b),w) in lo.iter_mut().zip(hi).zip(level) {
                        let x=*a; let y=*b * *w; *a=x+y; *b=x-y;
                    }
                }
            });
    }
    if coeffs.poly.len() >= (1 << 15) {
        let bits=coeffs.poly.len().trailing_zeros();
        coeffs.poly=(0..coeffs.poly.len()).into_par_iter()
            .map(|i| coeffs.poly[i.reverse_bits() >> (usize::BITS-bits)]).collect();
    } else {
        reverse_index_bits_in_place(&mut coeffs.poly);
    }
    Type1Polynomial { poly: coeffs.poly }
}

pub fn interpolate_over_boolean_hypercube_with_copy<F: PcsField>(
    evals: &Type2Polynomial<F>,
) -> (Type2Polynomial<F>, Type1Polynomial<F>) {
    if let Some((coeffs, reversed)) = super::quasar_gpu::interpolate(&evals.poly) {
        return (Type2Polynomial { poly: coeffs }, Type1Polynomial { poly: reversed });
    }
    //iterate over array, replacing even indices with (evals[i] - evals[(i+1)])
    let n = log2_strict(evals.poly.len());
    let mut coeffs = vec![F::ZERO; evals.poly.len()];
    let mut new_evals = vec![F::ZERO; evals.poly.len()];

    new_evals.par_iter_mut().zip(evals.poly.par_iter()).for_each(|(dst,src)| *dst=*src);
    coeffs.par_chunks_exact_mut(2).zip(evals.poly.par_chunks_exact(2)).for_each(|(dst,src)| {
        dst[0]=src[0]; dst[1]=src[1]-src[0];
    });

    for i in 2..n + 1 {
        let chunk_size = 1 << i;
        coeffs.par_chunks_mut(chunk_size).for_each(|chunk| {
            let half_chunk = chunk_size >> 1;
            let (lo, hi) = chunk.split_at_mut(half_chunk);
            if half_chunk >= 4096 {
                hi.par_iter_mut().zip(lo.par_iter()).for_each(|(b,a)| *b -= *a);
            } else {
                for (b,a) in hi.iter_mut().zip(lo) { *b -= *a; }
            }
        });
    }
    if new_evals.len() >= (1 << 15) {
        let bits=new_evals.len().trailing_zeros();
        new_evals=(0..new_evals.len()).into_par_iter()
            .map(|i| new_evals[i.reverse_bits() >> (usize::BITS-bits)]).collect();
    } else {
        reverse_index_bits_in_place(&mut new_evals);
    }
    (
        Type2Polynomial { poly: coeffs },
        Type1Polynomial { poly: new_evals },
    )
}

//helper function
fn rand_vec<F: PcsField>(size: usize, mut rng: &mut ChaCha8Rng) -> Vec<F> {
    (0..size).map(|_| F::random(&mut rng)).collect()
}
fn rand_chacha<F: PcsField>(mut rng: &mut ChaCha8Rng) -> F {
    let bytes = (F::NUM_BITS as usize).next_power_of_two() / 8;
    let mut dest: Vec<u8> = vec![0u8; bytes];
    rng.fill_bytes(&mut dest);
    from_raw_bytes::<F>(&dest)
}

pub fn log2_strict(n: usize) -> usize {
    let res = n.trailing_zeros();
    assert!(n.wrapping_shr(res) == 1, "Not a power of two: {n}");
    // Tell the optimizer about the semantics of `log2_strict`. i.e. it can replace `n` with
    // `1 << res` and vice versa.

    res as usize
}

pub fn merkelize<F: PcsField, H: Hash>(values: &Type1Polynomial<F>) -> Vec<Vec<Output<H>>> {
    if let Some(tree) = super::quasar_gpu::merkle::<F,H>(&[values.poly.as_slice()], 2) { return tree; }
    let log_v = log2_strict(values.poly.len());
    let mut tree = Vec::with_capacity(log_v);
    let mut hashes = vec![Output::<H>::default(); (values.poly.len() >> 1)];
    let method1 = Instant::now();
    hashes.par_iter_mut().enumerate().for_each(|(i, mut hash)| {
        let mut hasher = H::new();
        hasher.update_field_element(&values.poly[i + i]);
        hasher.update_field_element(&values.poly[i + i + 1]);
        *hash = hasher.finalize_fixed();
    });

    tree.push(hashes);

    let now = Instant::now();
    for i in 1..(log_v) {
        let oracle = tree[i - 1]
            .par_chunks_exact(2)
            .map(|ys| {
                let mut hasher = H::new();
                let mut hash = Output::<H>::default();
                hasher.update(&ys[0]);
                hasher.update(&ys[1]);
                hasher.finalize_fixed()
            })
            .collect::<Vec<_>>();

        tree.push(oracle);
    }
    tree
}

const STANDALONE_MERKLE_BLOCK: usize = 1024;

/// Build one small subtree serially and optionally retain one authentication path.
fn merkle_subtree<F: PcsField, H: Hash>(values: &[F], leaf: Option<usize>)
    -> (Output<H>, Vec<Output<H>>)
{
    let mut hasher = H::new();
    let mut layer = values.chunks_exact(2).map(|pair| {
        hasher.update_field_element(&pair[0]);
        hasher.update_field_element(&pair[1]);
        hasher.finalize_fixed_reset()
    }).collect::<Vec<_>>();
    let mut path = Vec::new();
    let mut width = layer.len();
    let mut index = leaf.unwrap_or(0);
    while width > 1 {
        if leaf.is_some() {
            let left = index & !1;
            path.push(layer[left].clone());
            path.push(layer[left+1].clone());
        }
        for parent in 0..width/2 {
            hasher.update(&layer[2*parent]);
            hasher.update(&layer[2*parent+1]);
            hasher.finalize_into_reset(&mut layer[parent]);
        }
        width >>= 1;
        index >>= 1;
    }
    (layer.swap_remove(0), path)
}

fn merkelize_compact<F: PcsField, H: Hash>(word: &Type1Polynomial<F>) -> Vec<Vec<Output<H>>> {
    if word.poly.len() <= STANDALONE_MERKLE_BLOCK {
        return merkelize::<F,H>(word);
    }
    let first = word.poly.par_chunks_exact(STANDALONE_MERKLE_BLOCK)
        .map(|block| merkle_subtree::<F,H>(block, None).0)
        .collect::<Vec<_>>();
    let mut tree = vec![first];
    while tree.last().unwrap().len() > 1 {
        let parents = tree.last().unwrap().par_chunks_exact(2).map(|pair| {
            let mut hasher = H::new();
            hasher.update(&pair[0]);
            hasher.update(&pair[1]);
            hasher.finalize_fixed()
        }).collect();
        tree.push(parents);
    }
    tree
}

/// Partition commitments into vector-leaf Merkle groups.
///
/// Commitments that share the same `batch_root` were produced by the same
/// `batch_commit` call and can share one vector-leaf Merkle authentication path
/// per BaseFold query. Commitments without a `batch_root` are treated as
/// singleton groups and use their ordinary Merkle root.
fn collect_batch_groups<F: PcsField, H: Hash>(
    comms: &[&BasefoldCommitment<F, H>],
) -> Vec<(Vec<usize>, Option<Output<H>>)> {
    let mut groups: Vec<(Vec<usize>, Option<Output<H>>)> = Vec::new();

    for (idx, comm) in comms.iter().enumerate() {
        if let Some(root) = &comm.batch_root {
            if let Some((indices, _)) = groups
                .iter_mut()
                .find(|(_, existing)| existing.as_ref() == Some(root))
            {
                indices.push(idx);
            } else {
                groups.push((vec![idx], Some(root.clone())));
            }
        } else {
            groups.push((vec![idx], None));
        }
    }

    groups
}

/// Build a vector-leaf Merkle tree for a batch of BaseFold commitments.
///
/// The i-th leaf hashes all sibling-pair values at codeword positions 2i and
/// 2i+1 across the whole batch:
///   H(C_0[2i], C_0[2i+1], ..., C_{m-1}[2i], C_{m-1}[2i+1]).
///
/// This is used by the optimized `batch_open` to replace `m` independent
/// Merkle paths per verifier query by a single shared Merkle path.
fn merkelize_batch_codewords_from_refs<F: PcsField, H: Hash>(
    comms: &[&BasefoldCommitment<F, H>],
) -> Vec<Vec<Output<H>>> {
    if super::quasar_gpu::current().is_some() {
        let rows = comms.iter().map(|c| c.codeword.poly.as_slice()).collect::<Vec<_>>();
        if let Some(tree) = super::quasar_gpu::merkle::<F,H>(&rows, 2) { return tree; }
    }
    assert!(!comms.is_empty(), "empty BaseFold batch commitment");

    let codeword_len = comms[0].codeword.poly.len();
    assert!(codeword_len.is_power_of_two());
    assert!(codeword_len >= 2);

    for comm in comms {
        assert_eq!(
            comm.codeword.poly.len(),
            codeword_len,
            "all BaseFold codewords in a batch must have the same length"
        );
    }

    let log_v = log2_strict(codeword_len);
    let mut tree = Vec::with_capacity(log_v);

    let mut hashes = vec![Output::<H>::default(); codeword_len >> 1];
    hashes.par_iter_mut().enumerate().for_each(|(i, hash)| {
        let mut hasher = H::new();
        let left = i << 1;
        let right = left + 1;

        for comm in comms {
            hasher.update_field_element(&comm.codeword.poly[left]);
            hasher.update_field_element(&comm.codeword.poly[right]);
        }

        *hash = hasher.finalize_fixed();
    });

    tree.push(hashes);

    for i in 1..log_v {
        let oracle = tree[i - 1]
            .par_chunks_exact(2)
            .map(|ys| {
                let mut hasher = H::new();
                hasher.update(&ys[0]);
                hasher.update(&ys[1]);
                hasher.finalize_fixed()
            })
            .collect::<Vec<_>>();

        tree.push(oracle);
    }

    tree
}

fn query_codeword_pair<F: PcsField>(query: &usize, codeword: &Vec<F>) -> (F, F) {
    let mut p0 = *query;
    let temp = p0;
    let mut p1 = p0 ^ 1;
    if p1 < p0 {
        p0 = p1;
        p1 = temp;
    }
    (codeword[p0], codeword[p1])
}

fn authenticate_batch_merkle_path<H: Hash, F: PcsField>(
    path: &Vec<Vec<Output<H>>>,
    leaves: &[(F, F)],
    mut x_index: usize,
) {
    let mut hasher = H::new();
    let mut hash = Output::<H>::default();

    for (left, right) in leaves {
        hasher.update_field_element(left);
        hasher.update_field_element(right);
    }
    hasher.finalize_into_reset(&mut hash);

    assert_eq!(hash, path[0][(x_index >> 1) % 2]);
    x_index >>= 1;

    for i in 0..path.len() {
        if i + 1 == path.len() {
            break;
        }

        let mut hasher = H::new();
        let mut hash = Output::<H>::default();
        hasher.update(&path[i][0]);
        hasher.update(&path[i][1]);
        hasher.finalize_into_reset(&mut hash);

        assert_eq!(hash, path[i + 1][(x_index >> 1) % 2]);
        x_index >>= 1;
    }
}

pub fn build_eq_x_r_vec<F: PcsField>(r: &[F]) -> Option<Vec<F>> {
    if let Some(values) = super::quasar_gpu::tensor(r, false) { return Some(values); }
    // we build eq(x,r) from its evaluations
    // we want to evaluate eq(x,r) over x \in {0, 1}^num_vars
    // for example, with num_vars = 4, x is a binary vector of 4, then
    //  0 0 0 0 -> (1-r0)   * (1-r1)    * (1-r2)    * (1-r3)
    //  1 0 0 0 -> r0       * (1-r1)    * (1-r2)    * (1-r3)
    //  0 1 0 0 -> (1-r0)   * r1        * (1-r2)    * (1-r3)
    //  1 1 0 0 -> r0       * r1        * (1-r2)    * (1-r3)
    //  ....
    //  1 1 1 1 -> r0       * r1        * r2        * r3
    // we will need 2^num_var evaluations

    let mut eval = Vec::new();
    build_eq_x_r_helper(r, &mut eval);

    Some(eval)
}

/// A helper function to build eq(x, r) recursively.
/// This function takes `r.len()` steps, and for each step it requires a maximum
/// `r.len()-1` multiplications.
fn build_eq_x_r_helper<F: PcsField>(r: &[F], buf: &mut Vec<F>) {
    assert!(!r.is_empty(), "r length is 0");

    if r.len() == 1 {
        // initializing the buffer with [1-r_0, r_0]
        buf.push(F::ONE - r[0]);
        buf.push(r[0]);
    } else {
        build_eq_x_r_helper(&r[1..], buf);

        // suppose at the previous step we received [b_1, ..., b_k]
        // for the current step we will need
        // if x_0 = 0:   (1-r0) * [b_1, ..., b_k]
        // if x_0 = 1:   r0 * [b_1, ..., b_k]
        // let mut res = vec![];
        // for &b_i in buf.iter() {
        //     let tmp = r[0] * b_i;
        //     res.push(b_i - tmp);
        //     res.push(tmp);
        // }
        // *buf = res;

        let mut res = vec![F::ZERO; buf.len() << 1];
        res.par_iter_mut().enumerate().for_each(|(i, val)| {
            let bi = buf[i >> 1];
            let tmp = r[0] * bi;
            if i & 1 == 0 {
                *val = bi - tmp;
            } else {
                *val = tmp;
            }
        });
        *buf = res;
    }
}

pub fn sum_check_first_round<F: PcsField>(
    mut eq: &mut Type1Polynomial<F>,
    mut bh_values: &mut Type1Polynomial<F>,
) -> Vec<F> {
    if let Some(coeffs) = super::quasar_gpu::native_sumcheck(&mut eq.poly, &mut bh_values.poly, None) { return coeffs; }
    one_level_interp_hc(&mut eq);
    one_level_interp_hc(&mut bh_values);
    parallel_pi(bh_values, eq)
}

pub fn one_level_interp_hc<F: PcsField>(mut evals: &mut Type1Polynomial<F>) {
    if (evals.poly.len() == 1) {
        return;
    }
    evals.poly.par_chunks_mut(2).for_each(|chunk| {
        chunk[1] = chunk[1] - chunk[0];
    });
}

pub fn one_level_reverse_interp_hc<F: PcsField>(mut evals: &mut Type1Polynomial<F>) {
    if (evals.poly.len() == 1) {
        return;
    }
    evals.poly.par_chunks_mut(2).for_each(|chunk| {
        chunk[1] = chunk[1] + chunk[0];
    });
}

pub fn one_level_eval_hc<F: PcsField>(mut evals: &mut Type1Polynomial<F>, challenge: F) {
    evals.poly = evals.poly.par_chunks_exact(2)
        .map(|chunk| chunk[0] + challenge * chunk[1]).collect();
}

pub fn p_i<F: PcsField>(evals: &Type1Polynomial<F>, eq: &Type1Polynomial<F>) -> Vec<F> {
    if (evals.poly.len() == 1) {
        return vec![evals.poly[0], evals.poly[0], evals.poly[0]];
    }
    //evals coeffs
    let mut coeffs = vec![F::ZERO, F::ZERO, F::ZERO];
    let mut i = 0;
    while (i < evals.poly.len()) {
        coeffs[0] += evals.poly[i] * eq.poly[i];
        coeffs[1] += evals.poly[i + 1] * eq.poly[i] + evals.poly[i] * eq.poly[i + 1];
        coeffs[2] += evals.poly[i + 1] * eq.poly[i + 1];
        i += 2;
    }

    coeffs
}

fn parallel_pi<F: PcsField>(evals: &Type1Polynomial<F>, eq: &Type1Polynomial<F>) -> Vec<F> {
    if (evals.poly.len() == 1) {
        return vec![evals.poly[0], evals.poly[0], evals.poly[0]];
    }
    assert_eq!(evals.poly.len(), eq.poly.len());
    let sums = evals.poly.par_chunks(2048).zip(eq.poly.par_chunks(2048))
        .map(|(a,b)| {
            let mut s=[F::ZERO;3];
            for (x,y) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
                s[0] += x[0]*y[0];
                s[1] += x[1]*y[0]+x[0]*y[1];
                s[2] += x[1]*y[1];
            }
            s
        }).reduce(|| [F::ZERO;3], |a,b| [a[0]+b[0],a[1]+b[1],a[2]+b[2]]);
    sums.to_vec()
}
/*
fn nd_array_pi<F: PcsField>(evals: &Vec<F>, eq: &Vec<F>) -> Vec<F> {
    if (evals.len() == 1) {
        return vec![evals[0], evals[0], evals[0]];
    }
    let evals_array = Array1::from(evals);
    let eq_array = Array1::from(eq);

    let evals_evens = Array1::from(evals.par_iter().enumerate().filter(|(i,x)| i%2 == 0).collect::<Vec<F>>());

    let evals_odd = Array1::from(evals.par_iter().enumerate().filter(|(i,x)| i%2 != 0).collect::<Vec<F>>());

    let eq_evens = Array1::from(eq.par_iter().enumerate().filter(|(i,x)| i%2 == 0).collect::<Vec<F>>());

    let eq_odd = Array1::from(eq.par_iter().enumerate().filter(|(i,x)| i%2 != 0).collect::<Vec<F>>());
    let dot1 = evals_array.dot(eq_array);
    let dot2 = evals_odd.dot(eq_even);
    let dot3 = evals_even.dot(eq_odd);
    let dot4 = evals_odd.dot(eq_odd);
    return vec![dot1,dot2 + dot3, dot4];
}
*/
#[test]
fn test_sumcheck() {
    let i = 25;
    let mut rng = ChaCha8Rng::from_entropy();
    let evals = Type1Polynomial {
        poly: rand_vec::<Mersenne61>(1 << i, &mut rng),
    };
    let eq = Type1Polynomial {
        poly: rand_vec::<Mersenne61>(1 << i, &mut rng),
    };
    let now = Instant::now();
    let coeffs1 = p_i(&evals, &eq);
    //    println!("original {:?}", now.elapsed());

    let now = Instant::now();
    let coeffs2 = parallel_pi(&evals, &eq);
    //    println!("new {:?}", now.elapsed());
    assert_eq!(coeffs1, coeffs2);
}

fn sum_check<F: PcsField>(
    poly: Type1Polynomial<F>,
    point: Vec<F>,
    num_vars: usize,
    num_rounds: usize,
    eq: Vec<F>,
) -> Vec<Vec<F>> {
    let mut eval = F::ZERO;
    let mut bh_evals = Type1Polynomial {
        poly: Vec::with_capacity(1 << num_vars),
    };
    for i in 0..eq.len() {
        eval = eval + poly.poly[i] * eq[i];
        bh_evals.poly.push(poly.poly[i]);
    }

    let mut eq = Type1Polynomial { poly: eq };
    let mut sum_check_oracles_vec = Vec::with_capacity(num_rounds + 1);

    let mut sum_check_oracle = sum_check_first_round::<F>(&mut eq, &mut bh_evals);
    sum_check_oracles_vec.push(sum_check_oracle.clone());
    for i in 0..(num_rounds) {
        let mut rng = ChaCha8Rng::from_entropy();
        let challenge: F = rand_chacha(&mut rng);

        sum_check_oracle = sum_check_challenge_round(&mut eq, &mut bh_evals, challenge);

        sum_check_oracles_vec.push(sum_check_oracle.clone());
    }
    sum_check_oracles_vec
}
#[test]
fn time_sumcheck() {
    let i = 23;
    let mut rng = ChaCha8Rng::from_entropy();
    let evals = Type1Polynomial {
        poly: rand_vec::<Mersenne127>((1 << i), &mut rng),
    };
    let point = rand_vec::<Mersenne127>(i, &mut rng);
    let mut eq = build_eq_x_r_vec::<Mersenne127>(&point).unwrap();
    let now = Instant::now();
    (0..60).into_par_iter().for_each(|x| {
        let oracles = sum_check(evals.clone(), point.clone(), i, i, eq.clone());
    });
    println!("now.elased() {:?}", now.elapsed());
}

pub fn sum_check_challenge_round<F: PcsField>(
    mut eq: &mut Type1Polynomial<F>,
    mut bh_values: &mut Type1Polynomial<F>,
    challenge: F,
) -> Vec<F> {
    if let Some(coeffs) = super::quasar_gpu::native_sumcheck(&mut eq.poly, &mut bh_values.poly, Some(challenge)) { return coeffs; }
    one_level_eval_hc(&mut bh_values, challenge);
    one_level_eval_hc(&mut eq, challenge);

    one_level_interp_hc(&mut eq);
    one_level_interp_hc(&mut bh_values);

    parallel_pi(&bh_values, &eq)
    //p_i(&bh_values, &eq)
}

fn query_binary_table<F: PcsField>(
    table: &Vec<Vec<(F, F)>>,
    level: usize,
    index: usize,
    subspace: &BinarySubspace<F>,
) -> (F, F) {
    assert_eq!(table[level].len(), 1 << level);
    let half_block = (1 << level);
    assert_eq!(index < half_block, true);
    let even = table[level][index % half_block].0;
    let twiddle_accesses = OnTheFlyTwiddleAccess::generate(&subspace).unwrap();
    let odd = twiddle_accesses[table.len() - level].get_odd_from_even(even);
    (even, odd)
}

fn basefold_one_round_by_interpolation_weights<F: PcsField>(
    table: &Vec<Vec<(F, F)>>,
    table_offset: usize,
    values: &Type1Polynomial<F>,
    challenge: F,
    num_vars: usize,
    log_rate: usize,
    code_type: String,
) -> Type1Polynomial<F> {
    if code_type == "random" || code_type == "random_explicit" {
        let level = &table[table.len()-1-table_offset];
        if let Some(poly) = super::quasar_gpu::fold(&values.poly, level, challenge) { return Type1Polynomial { poly }; }
    }
    let mut subspace = BinarySubspace::<F>::with_dim(num_vars + log_rate + 1)
        .ok()
        .unwrap();
    let twiddle_accesses = OnTheFlyTwiddleAccess::generate(&subspace).unwrap();
    let leveli = table.len() - 1 - table_offset;
    let level = &table[leveli];
    assert_eq!(1 << leveli, values.poly.len() >> 1);
    let fold = values
        .poly
        .par_chunks_exact(2)
        .enumerate()
        .map(|(i, ys)| {
            let mut x1 = F::ZERO;
            let mut x0 = F::ZERO;
            if code_type == "binary_rs" {
                (x0, x1) = query_binary_table(table, leveli, i, &subspace);
            } else {
                x0 = level[i].0;
                x1 = -x0;
            }
            if code_type.ends_with("_evals") {
                fold_gold_evaluation_pair(ys[0], ys[1], level[i].1, challenge)
            } else {
                interpolate2_weights::<F>([(x0, ys[0]), (x1, ys[1])], level[i].1, challenge)
            }
        })
        .collect::<Vec<_>>();
    Type1Polynomial { poly: fold }
}

/// Invert H_2 diag(1,t), then evaluate the two Boolean values at r.
fn fold_gold_evaluation_pair<F: PcsField>(y0:F, y1:F, negative_half_inverse:F, r:F) -> F {
    let a=y0.double()-y1;
    let b=(y1-y0)*(-negative_half_inverse.double());
    (F::ONE-r)*a+r*b
}

fn basefold_one_round_by_interpolation_weights_not_faster<F: PcsField>(
    table: &Vec<Vec<(F, F)>>,
    table_offset: usize,
    values: &Vec<F>,
    challenge: F,
) -> Vec<F> {
    let level = &table[table.len() - 1 - table_offset];
    let mut new_values = vec![F::ZERO; values.len() >> 1];
    new_values.par_iter_mut().enumerate().for_each(|(i, v)| {
        *v = interpolate2_weights::<F>(
            [
                (level[i].0, values[2 * i]),
                (-(level[i].0), values[2 * i + 1]),
            ],
            level[i].1,
            challenge,
        )
    });
    new_values
}

fn basefold_get_query<F: PcsField>(
    first_oracle: &Type1Polynomial<F>,
    oracles: &Vec<Type1Polynomial<F>>,
    mut x_index: usize,
) -> (Vec<(F, F)>, Vec<usize>) {
    let mut queries = Vec::with_capacity(oracles.len() + 1);
    let mut indices = Vec::with_capacity(oracles.len() + 1);

    let mut p0 = x_index;
    let mut p1 = x_index ^ 1;

    if (p1 < p0) {
        p0 = x_index ^ 1;
        p1 = x_index;
    }
    queries.push((first_oracle.poly[p0], first_oracle.poly[p1]));
    indices.push(p0);
    x_index >>= 1;

    for oracle in oracles {
        let mut p0 = x_index;
        let mut p1 = x_index ^ 1;
        if (p1 < p0) {
            p0 = x_index ^ 1;
            p1 = x_index;
        }
        queries.push((oracle.poly[p0], oracle.poly[p1]));
        indices.push(p0);
        x_index >>= 1;
    }

    return (queries, indices);
}

pub fn get_merkle_path<H: Hash, F: PcsField>(
    tree: &Vec<Vec<Output<H>>>,
    mut x_index: usize,
    root: bool,
) -> Vec<(Output<H>, Output<H>)> {
    let mut queries = Vec::with_capacity(tree.len());
    x_index >>= 1;
    for oracle in tree {
        let mut p0 = x_index;
        let mut p1 = x_index ^ 1;
        if (p1 < p0) {
            p0 = x_index ^ 1;
            p1 = x_index;
        }
        if (oracle.len() == 1) {
            if (root) {
                queries.push((oracle[0].clone(), oracle[0].clone()));
            }
            break;
        }
        queries.push((oracle[p0].clone(), oracle[p1].clone()));
        x_index >>= 1;
    }

    return queries;
}

fn write_merkle_path<H: Hash, F: PcsField>(
    tree: &Vec<Vec<Output<H>>>,
    mut x_index: usize,
    transcript: &mut impl TranscriptWrite<Output<H>, F>,
) -> Result<(), Error> {
    x_index >>= 1;
    for oracle in tree {
        let mut p0 = x_index;
        let mut p1 = x_index ^ 1;
        if (p1 < p0) {
            p0 = x_index ^ 1;
            p1 = x_index;
        }
        if (oracle.len() == 1) {
            //	    transcript.write_commitment(&oracle[0]);
            break;
        }
        transcript.write_commitment(&oracle[p0])?;
        transcript.write_commitment(&oracle[p1])?;
        x_index >>= 1;
    }
    Ok(())
}

fn write_standalone_merkle_path<H: Hash, F: PcsField>(
    tree: &Vec<Vec<Output<H>>>,
    word: &Type1Polynomial<F>,
    index: usize,
    transcript: &mut impl TranscriptWrite<Output<H>, F>,
) -> Result<(), Error> {
    let missing = word.poly.len().ilog2() as usize - tree.len();
    if missing > 0 {
        let block_len = 1 << (missing+1);
        let start = index / block_len * block_len;
        let (root, path) = merkle_subtree::<F,H>(&word.poly[start..start+block_len], Some((index-start)>>1));
        if root != tree[0][start/block_len] {
            return Err(Error::InvalidPcsOpen("BaseFold rebuilt Merkle subtree mismatch".into()));
        }
        transcript.write_commitments(&path)?;
    }
    write_merkle_path::<H,F>(tree, index >> missing, transcript)
}

fn authenticate_merkle_path<H: Hash, F: PcsField>(
    path: &Vec<Vec<Output<H>>>,
    leaves: (F, F),
    mut x_index: usize,
) {
    let mut hasher = H::new();
    let mut hash = Output::<H>::default();
    hasher.update_field_element(&leaves.0);
    hasher.update_field_element(&leaves.1);
    hasher.finalize_into_reset(&mut hash);

    assert_eq!(hash, path[0][(x_index >> 1) % 2]);
    x_index >>= 1;
    for i in 0..path.len() {
        if (i + 1 == path.len()) {
            break;
        }
        let mut hasher = H::new();
        let mut hash = Output::<H>::default();
        hasher.update(&path[i][0]);
        hasher.update(&path[i][1]);
        hasher.finalize_into_reset(&mut hash);

        assert_eq!(hash, path[i + 1][(x_index >> 1) % 2]);
        x_index >>= 1;
    }
}

fn authenticate_merkle_path_root<H: Hash, F: PcsField>(
    path: &Vec<Vec<Output<H>>>,
    leaves: (F, F),
    mut x_index: usize,
    root: &Output<H>,
) {
    let mut hasher = H::new();
    let mut hash = Output::<H>::default();
    hasher.update_field_element(&leaves.0);
    hasher.update_field_element(&leaves.1);
    hasher.finalize_into_reset(&mut hash);

    assert_eq!(hash, path[0][(x_index >> 1) % 2]);
    x_index >>= 1;
    for i in 0..path.len() - 1 {
        let mut hasher = H::new();
        let mut hash = Output::<H>::default();
        hasher.update(&path[i][0]);
        hasher.update(&path[i][1]);
        hasher.finalize_into_reset(&mut hash);

        assert_eq!(hash, path[i + 1][(x_index >> 1) % 2]);
        x_index >>= 1;
    }
    let mut hasher = H::new();
    let mut hash = Output::<H>::default();
    hasher.update(&path[path.len() - 1][0]);
    hasher.update(&path[path.len() - 1][1]);
    hasher.finalize_into_reset(&mut hash);
    assert_eq!(&hash, root);
}

pub fn interpolate2_weights<F: PcsField>(points: [(F, F); 2], weight: F, x: F) -> F {
    // a0 -> a1
    // b0 -> b1
    // x  -> a1 + (x-a0)*(b1-a1)/(b0-a0)
    let (a0, a1) = points[0];
    let (b0, b1) = points[1];
    //    assert_ne!(a0, b0);
    a1 + (x - a0) * (b1 - a1) * weight
}

pub fn query_point<F: PcsField>(
    block_length: usize,
    eval_index: usize,
    mut rng: &mut ChaCha8Rng,
    level: usize,
    mut cipher: &mut ctr::Ctr32LE<aes::Aes128>,
) -> F {
    let level_index = eval_index % (block_length);
    let mut el = query_root_table_from_rng_aes::<F>(
        level,
        (level_index % (block_length >> 1)),
        &mut rng,
        &mut cipher,
    );

    if level_index >= (block_length >> 1) {
        el = -F::ONE * el;
    }

    return el;
}

pub fn query_point_binary_rs<F: PcsField>(
    block_length: usize,
    eval_index: usize,
    level: usize,
    subspace: &BinarySubspace<F>,
    log_total_block_length: usize,
) -> (F, F) {
    let level_index = eval_index % block_length;
    let half_block = block_length >> 1;
    let left_index = level_index % half_block;

    let twiddle_accesses = OnTheFlyTwiddleAccess::generate(&subspace).unwrap();

    let ri0 = left_index; //reverse_bits(left_index, level);

    twiddle_accesses[log_total_block_length - level].get_pair(level - 1, ri0)
    /*if level_index >= half_block{
        w_1
    }
    else{
        w_0
    }*/
}
/*
#[test]
fn test_query_point(){
    use crate::util::binary_extension_fields::B128;

    //first create a table
    let poly_size = 1 << 4;
    let log_rate = 1;
    let table = get_table_additive_binary::<B128>(poly_size, log_rate);

    let lg_n: usize = log_rate + log2_strict(poly_size);
    let level = lg_n - 1;
    let index = 18;
    let mut sim_index = index;
    if index >= ((1 << level) >> 1){
        sim_index = index % ((1 << level) >> 1);
    }
    let subspace = BinarySubspace::<B128>::with_dim(lg_n).ok().unwrap();

    let actual_pair = query_binary_table(&table.0, level, sim_index, &subspace);
    let mut actual = B128::ZERO;
    if index >= ((1 << level) >> 1){
        actual = actual_pair.1;
    }
    else{
        actual = actual_pair.0;
    }

    let sim = query_point_binary_rs::<B128>(1 << lg_n, index, level, &subspace);

    assert_eq!(actual,sim);


}
*/
pub fn query_root_table_from_rng<F: PcsField>(
    level: usize,
    index: usize,
    rng: &mut ChaCha8Rng,
) -> F {
    let mut level_offset: u128 = 1;
    for lg_m in 1..=level {
        let half_m = 1 << (lg_m - 1);
        level_offset += half_m;
    }
    //this is 512  because of the implementation of random in the ff rust library
    //    let pos = ((level_offset + (index as u128)) * (512))
    let pos = ((level_offset + (index as u128))
        * ((F::NUM_BITS as usize).next_power_of_two() as u128))
        .checked_div(32)
        .unwrap();

    rng.set_word_pos(pos);

    let res = rand_chacha::<F>(rng);

    res
}

pub fn query_root_table_from_rng_aes<F: PcsField>(
    level: usize,
    index: usize,
    rng: &mut ChaCha8Rng,
    cipher: &mut ctr::Ctr32LE<aes::Aes128>,
) -> F {
    let mut level_offset: u128 = 1;
    for lg_m in 1..=level {
        let half_m = 1 << (lg_m - 1);
        level_offset += half_m;
    }

    let pos = ((level_offset + (index as u128))
        * ((F::NUM_BITS as usize).next_power_of_two() as u128))
        .checked_div(8)
        .unwrap();

    cipher.seek(pos);

    let bytes = (F::NUM_BITS as usize).next_power_of_two() / 8;
    let mut dest: Vec<u8> = vec![0u8; bytes];
    cipher.apply_keystream(&mut dest);

    let res = from_raw_bytes::<F>(&dest);

    res
}

pub fn interpolate2<F: PcsField>(points: [(F, F); 2], x: F) -> F {
    // a0 -> a1
    // b0 -> b1
    // x  -> a1 + (x-a0)*(b1-a1)/(b0-a0)
    let (a0, a1) = points[0];
    let (b0, b1) = points[1];
    assert_ne!(a0, b0);
    a1 + (x - a0) * (b1 - a1) * (b0 - a0).invert().unwrap()
}

fn degree_2_zero_plus_one<F: PcsField>(poly: &Vec<F>) -> F {
    poly[0] + poly[0] + poly[1] + poly[2]
}

fn degree_2_eval<F: PcsField>(poly: &Vec<F>, point: F) -> F {
    poly[0] + point * poly[1] + point * point * poly[2]
}

pub fn interpolate_over_boolean_hypercube<F: PcsField>(mut evals: Vec<F>) -> Vec<F> {
    //iterate over array, replacing even indices with (evals[i] - evals[(i+1)])
    let n = log2_strict(evals.len());
    for i in 1..n + 1 {
        let chunk_size = 1 << i;
        evals.par_chunks_mut(chunk_size).for_each(|chunk| {
            let half_chunk = chunk_size >> 1;
            for j in half_chunk..chunk_size {
                chunk[j] = chunk[j] - chunk[j - half_chunk];
            }
        });
    }
    reverse_index_bits_in_place(&mut evals);
    evals
}

pub fn multilinear_evaluation_ztoa<F: PcsField>(poly: &mut Type2Polynomial<F>, point: &Vec<F>) {
    reverse_index_bits_in_place(&mut poly.poly);
    let n = log2_strict(poly.poly.len());
    for p in point {
        poly.poly.par_chunks_mut(2).for_each(|chunk| {
            chunk[0] = chunk[0] + *p * chunk[1];
            chunk[1] = chunk[0];
        });
        poly.poly = poly
            .poly
            .iter()
            .enumerate()
            .filter(|(i, e)| i % 2 == 0)
            .map(|(i, e)| *e)
            .collect::<Vec<F>>();
    }
    reverse_index_bits_in_place(&mut poly.poly);
}

pub fn multilinear_evaluation_atoz<F: PcsField>(poly: &mut Vec<F>, point: &Vec<F>) {
    let n = log2_strict(poly.len());
    //    assert_eq!(point.len(),n);
    for p in point {
        poly.par_chunks_mut(2).for_each(|chunk| {
            chunk[0] = *p * chunk[0] + chunk[1];
            chunk[1] = chunk[0];
        });
        poly.dedup();
    }
}
#[test]
fn bench_multilinear_eval() {
    use crate::util::ff_255::ff255::Ft255;
    for i in 10..27 {
        let mut rng = ChaCha8Rng::from_entropy();
        let mut poly = Type2Polynomial {
            poly: rand_vec::<Ft255>(1 << i, &mut rng),
        };
        let point = rand_vec::<Ft255>(i, &mut rng);
        let now = Instant::now();
        multilinear_evaluation_ztoa(&mut poly, &point);
        println!(
            "time for multilinear eval degree i {:?} : {:?}",
            i,
            now.elapsed().as_millis()
        );
    }
}
fn from_raw_bytes<F: PcsField>(bytes: &Vec<u8>) -> F {
    let mut res = F::ZERO;
    bytes.into_iter().for_each(|b| {
        res += F::from(u64::from(*b));
    });
    res
}

fn base_field_leaf<H: Hash, F: PcsField>(values: &[F], width: usize) -> Result<Output<H>, Error> {
    let repr = [values[0].to_repr(), values[1].to_repr()];
    let [left, right] = repr.each_ref().map(AsRef::as_ref);
    if left.len() < width || right.len() < width
        || left[width..].iter().chain(&right[width..]).any(|&x| x != 0)
    {
        return Err(Error::InvalidPcsOpen("non-base-field value in commitment".into()));
    }
    Ok(H::hash_pair(&left[..width], &right[..width]))
}

fn reed_solomon_into<F: Field>(input: &[F], mut target: impl AsMut<[F]>, domain: &Vec<F>) {
    target
        .as_mut()
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, target)| *target = horner(input, &domain[i]));
}

fn check_rs_sumcheck_endpoint<F: PcsField>(
    point: &[F], challenges: &[F], values: &Type1Polynomial<F>,
    eq: &Type1Polynomial<F>, rounds: &[Vec<F>],
) -> Result<(), Error> {
    let d = challenges.len();
    if d >= point.len() || values.poly.len() != 1usize << (point.len() - d)
        || eq.poly.len() != values.poly.len() || rounds.len() != d + 1 {
        return Err(Error::InvalidPcsOpen("BaseFold RS terminal shape".into()));
    }
    let factor = point[..d].iter().zip(challenges).fold(F::ONE, |acc, (z, r)| {
        acc * ((*z * *r) + (F::ONE - *z) * (F::ONE - *r))
    });
    let mut expected = Type1Polynomial { poly: build_eq_x_r_vec(&point[d..]).unwrap() };
    for x in &mut expected.poly { *x *= factor; }
    one_level_interp_hc(&mut expected);
    if expected != *eq || p_i(values, eq) != rounds[d] {
        return Err(Error::InvalidPcsOpen("BaseFold RS sumcheck endpoint binding".into()));
    }
    Ok(())
}

fn virtual_open<F: PcsField>(
    num_vars: usize,
    num_rounds: usize,
    eq: &mut Type1Polynomial<F>,
    bh_evals: &mut Type1Polynomial<F>,
    last_oracle: &Type1Polynomial<F>,
    point: &Vec<F>,
    challenges: &mut Vec<F>,
    table: &Vec<Vec<(F, F)>>,
    sum_check_oracles: &mut Vec<Vec<F>>,
    log_rate: usize,
    code_type: String,
) {
    let mut rng = ChaCha8Rng::from_entropy();
    let rounds = num_vars - num_rounds;

    let mut oracles = Vec::with_capacity(rounds);
    let mut new_oracle = last_oracle;
    for round in 0..rounds {
        let challenge: F = rand_chacha(&mut rng);
        challenges.push(challenge);

        sum_check_oracles.push(sum_check_challenge_round(eq, bh_evals, challenge));

        oracles.push(basefold_one_round_by_interpolation_weights::<F>(
            &table,
            round + num_rounds,
            &new_oracle,
            challenge,
            num_vars,
            log_rate,
            code_type.clone(),
        ));
        new_oracle = &oracles[round];
    }

    let mut no = new_oracle.clone();
    no.poly.dedup();
    assert_eq!(no.poly.len(), 1, "BaseFold terminal repetition code mismatch");

    //verify it information-theoretically
    let mut eq_r_ = F::ONE;
    for i in 0..challenges.len() {
        eq_r_ = eq_r_ * (challenges[i] * point[i] + (F::ONE - challenges[i]) * (F::ONE - point[i]));
    }
    let last_challenge = challenges[challenges.len() - 1];

    assert_eq!(
        degree_2_eval(&sum_check_oracles[challenges.len() - 1], last_challenge),
        eq_r_ * no.poly[0]
    );
}
#[derive(Default)]
struct FoldStageTiming {
    sumcheck: Duration,
    merkle: Duration,
}
//outputs (trees, sumcheck_oracles, oracles, bh_evals, eq, eval)
fn commit_phase<F: PcsField, H: Hash>(
    point: &Point<F, MultilinearPolynomial<F>>, comm: &BasefoldCommitment<F,H>,
    transcript: &mut impl TranscriptWrite<Output<H>,F>, num_vars: usize, num_rounds: usize,
    table_w_weights: &Vec<Vec<(F,F)>>, code_type: String, log_rate: usize,
    timing: &mut FoldStageTiming,
) -> (Vec<Vec<Vec<Output<H>>>>, Vec<Vec<F>>, Vec<Type1Polynomial<F>>, Type1Polynomial<F>, Type1Polynomial<F>, F) {
    commit_phase_components::<F,H>(point,&comm.codeword,&comm.codeword_tree,&comm.bh_evals,transcript,num_vars,num_rounds,table_w_weights,code_type,log_rate,timing,false)
}
fn commit_phase_components<F: PcsField, H: Hash>(
    point: &Point<F, MultilinearPolynomial<F>>, codeword: &Type1Polynomial<F>,
    codeword_tree: &Vec<Vec<Output<H>>>, bh_values: &Type1Polynomial<F>,
    transcript: &mut impl TranscriptWrite<Output<H>,F>, num_vars: usize, num_rounds: usize,
    table_w_weights: &Vec<Vec<(F,F)>>, code_type: String, log_rate: usize,
    timing: &mut FoldStageTiming,
    compact_merkle: bool,
) -> (Vec<Vec<Vec<Output<H>>>>, Vec<Vec<F>>, Vec<Type1Polynomial<F>>, Type1Polynomial<F>, Type1Polynomial<F>, F) {
    let mut oracles = Vec::with_capacity(num_vars);

    let mut trees = Vec::with_capacity(num_vars);

    let mut new_tree = codeword_tree;
    let mut root = new_tree[new_tree.len() - 1][0].clone();
    let mut new_oracle = codeword;

    let num_rounds = num_rounds;

    let initial_start = Instant::now();
    let mut eq = build_eq_x_r_vec::<F>(&point).unwrap();
    let mut eval = F::ZERO;
    let mut bh_evals = Type1Polynomial {
        poly: bh_values.poly[..eq.len()].to_vec(),
    };
    let gpu_enabled = super::quasar_gpu::enabled::<F>();
    if gpu_enabled {
        // The values were copied above for both CPU and GPU paths.
    } else {
        eval = bh_evals.poly.par_iter().zip(eq.par_iter()).map(|(x,y)| *x * *y).sum();
    }

    let mut eq = Type1Polynomial { poly: eq };
    let mut sum_check_oracles_vec = Vec::with_capacity(num_rounds + 1);
    let mut sum_check_oracle = sum_check_first_round::<F>(&mut eq, &mut bh_evals);
    if gpu_enabled {
        // The first GPU reduction already computed the coefficients of the
        // product polynomial: g(0)+g(1) is the original inner product.
        eval = sum_check_oracle[0].double() + sum_check_oracle[1] + sum_check_oracle[2];
    }
    sum_check_oracles_vec.push(sum_check_oracle.clone());
    timing.sumcheck += initial_start.elapsed();

    for i in 0..(num_rounds) {
        transcript.write_commitment(&root).unwrap();
        transcript.write_field_elements(&sum_check_oracle);

        let challenge: F = transcript.squeeze_challenge();

        let start = Instant::now();
        sum_check_oracle = sum_check_challenge_round(&mut eq, &mut bh_evals, challenge);
        timing.sumcheck += start.elapsed();

        sum_check_oracles_vec.push(sum_check_oracle.clone());

        oracles.push(basefold_one_round_by_interpolation_weights::<F>(
            &table_w_weights,
            i,
            new_oracle,
            challenge,
            num_vars,
            log_rate,
            code_type.clone(),
        ));

        new_oracle = &oracles[i];

        let start = Instant::now();
        trees.push(if compact_merkle {
            merkelize_compact::<F,H>(new_oracle)
        } else {
            merkelize::<F,H>(new_oracle)
        });
        timing.merkle += start.elapsed();

        root = trees[i][trees[i].len() - 1][0].clone();
    }
    transcript.write_field_elements(&sum_check_oracle);
    return (trees, sum_check_oracles_vec, oracles, bh_evals, eq, eval);
}

fn basefold_query_indices<F: PcsField>(challenges: &[F], n: usize) -> Vec<usize> {
    challenges.iter().map(|c| {
        let repr = c.to_repr();
        u32::from_be_bytes(repr.as_ref()[..4].try_into().unwrap()) as usize % n
    }).collect()
}

fn query_phase<F: PcsField, H: Hash>(
    transcript: &mut impl TranscriptWrite<Output<H>, F>,
    first_oracle: &Type1Polynomial<F>,
    oracles: &Vec<Type1Polynomial<F>>,
    num_verifier_queries: usize,
) -> (Vec<(Vec<(F, F)>, Vec<usize>)>, Vec<usize>) {
    let mut queries = transcript.squeeze_challenges(num_verifier_queries);

    let queries_usize: Vec<usize> = queries
        .iter()
        .map(|x_index| {
            let x_rep = (*x_index).to_repr();
            let mut x: &[u8] = x_rep.as_ref();
            let (int_bytes, rest) = x.split_at(std::mem::size_of::<u32>());
            let x_int: u32 = u32::from_be_bytes(int_bytes.try_into().unwrap());
            ((x_int as usize) % first_oracle.poly.len()).into()
        })
        .collect_vec();

    (
        queries_usize
            .par_iter()
            .map(|x_index| {
                return basefold_get_query::<F>(first_oracle, &oracles, *x_index);
            })
            .collect(),
        queries_usize,
    )
}

fn verifier_query_phase<F: PcsField, H: Hash>(
    query_challenges: &Vec<F>,
    query_merkle_paths: &Vec<Vec<Vec<Vec<Output<H>>>>>,
    sum_check_oracles: &Vec<Vec<F>>,
    fold_challenges: &Vec<F>,
    queries: &Vec<Vec<&[F]>>,
    num_rounds: usize,
    num_vars: usize,
    log_rate: usize,
    roots: &Vec<Output<H>>,
    rng: ChaCha8Rng,
    eval: &F,
    code_type: &str,
    explicit_twiddles: Option<&Vec<Vec<(F, F)>>>,
    paths_verified: bool,
) -> Vec<usize> {
    println!("VERIFIER QUERY PHASE");
    println!("CHALLENGES LENGTH {:?}", query_challenges.len());

    // Multi-query support.
    //
    // The prover writes one query transcript for each verifier query.
    // Therefore the verifier must check all query transcripts, not only one.
    assert_eq!(
        queries.len(),
        query_challenges.len(),
        "number of query transcripts must match number of query challenges"
    );

    if !paths_verified {
        assert_eq!(query_merkle_paths.len(), query_challenges.len(),
            "number of Merkle query paths must match number of query challenges");
    }

    assert_eq!(
        roots.len(),
        num_rounds,
        "BaseFold should contain one committed root per folding round"
    );

    assert_eq!(
        fold_challenges.len(),
        num_rounds,
        "BaseFold should contain one folding challenge per folding round"
    );

    let n = 1usize << (num_vars + log_rate);

    let mut queries_usize: Vec<usize> = query_challenges
        .par_iter()
        .map(|x_index| {
            let x_repr = (*x_index).to_repr();
            let x_bytes: &[u8] = x_repr.as_ref();

            let (int_bytes, _) = x_bytes.split_at(std::mem::size_of::<u32>());

            let x_int: u32 = u32::from_be_bytes(int_bytes.try_into().unwrap());

            (x_int as usize) % n
        })
        .collect();

    // Reconstruct the same randomness used to generate the BaseFold folding domain.
    let mut key: [u8; 16] = [0u8; 16];
    let mut iv: [u8; 16] = [0u8; 16];

    let mut rng = rng.clone();
    rng.set_word_pos(0);
    rng.fill_bytes(&mut key);
    rng.fill_bytes(&mut iv);

    type Aes128Ctr64LE = ctr::Ctr32LE<aes::Aes128>;

    let cipher = Aes128Ctr64LE::new(
        GenericArray::from_slice(&key[..]),
        GenericArray::from_slice(&iv[..]),
    );

    let subspace = BinarySubspace::<F>::with_dim(num_vars + log_rate + 1)
        .ok()
        .unwrap();

    // Check every BaseFold query independently.
    queries_usize
        .iter_mut()
        .enumerate()
        .for_each(|(qi, query_index)| {
            assert!(
                queries[qi].len() >= num_rounds + 1,
                "each query transcript must contain num_rounds + 1 query pairs"
            );

            if !paths_verified {
                assert!(query_merkle_paths[qi].len() >= num_rounds,
                    "each query must contain one Merkle path per folding round");
            }

            let mut cipher = cipher.clone();
            let mut rng = rng.clone();

            let mut cur_index = *query_index;
            let cur_queries = &queries[qi];

            for i in 0..num_rounds {
                let temp = cur_index;
                let mut other_index = cur_index ^ 1;

                if other_index < cur_index {
                    cur_index = other_index;
                    other_index = temp;
                }

                assert_eq!(
                    cur_index % 2,
                    0,
                    "BaseFold query index should be normalized to the even sibling"
                );

                let ri0 = reverse_bits(cur_index, num_vars + log_rate - i);

                let (x0, x1): (F, F) = if let Some(table) = explicit_twiddles {
                    let x0 = table[num_vars + log_rate - i - 1][cur_index / 2].0;
                    (x0, -x0)
                } else if code_type == "binary_rs" {
                    query_point_binary_rs::<F>(
                        1usize << (num_vars + log_rate - i),
                        ri0,
                        num_vars + log_rate - i - 1,
                        &subspace,
                        num_vars + log_rate,
                    )
                } else {
                    let x0: F = query_point::<F>(
                        1usize << (num_vars + log_rate - i),
                        ri0,
                        &mut rng,
                        num_vars + log_rate - i - 1,
                        &mut cipher,
                    );

                    (x0, -x0)
                };

                let folded_query = if code_type.ends_with("_evals") {
                    let table=explicit_twiddles.expect("evaluation-basis folding weights");
                    fold_gold_evaluation_pair(cur_queries[i][0], cur_queries[i][1],
                        table[num_vars + log_rate - i - 1][cur_index / 2].1, fold_challenges[i])
                } else if let Some(table) = explicit_twiddles {
                    interpolate2_weights::<F>(
                        [(x0, cur_queries[i][0]), (x1, cur_queries[i][1])],
                        table[num_vars + log_rate - i - 1][cur_index / 2].1,
                        fold_challenges[i],
                    )
                } else {
                    interpolate2::<F>([(x0, cur_queries[i][0]), (x1, cur_queries[i][1])], fold_challenges[i])
                };

                assert_eq!(
                    folded_query,
                    cur_queries[i + 1][(cur_index >> 1) % 2],
                    "BaseFold query folding consistency failed"
                );

                if !paths_verified {
                    authenticate_merkle_path_root::<H, F>(
                        &query_merkle_paths[qi][i],
                        (cur_queries[i][0], cur_queries[i][1]), cur_index, &roots[i],
                    );
                }

                cur_index >>= 1;
            }
        });

    // Sumcheck consistency checks.
    assert_eq!(
        eval,
        &degree_2_zero_plus_one(&sum_check_oracles[0]),
        "BaseFold first sumcheck claim mismatch"
    );

    // Once all variables are folded there is no next sumcheck polynomial:
    // virtual_open checks the final evaluation directly against the constant
    // repetition-code oracle. The extra three transmitted values are not a round.
    let linked_rounds = fold_challenges.len() - usize::from(num_rounds == num_vars);
    for i in 0..linked_rounds {
        assert_eq!(
            degree_2_eval(&sum_check_oracles[i], fold_challenges[i]),
            degree_2_zero_plus_one(&sum_check_oracles[i + 1]),
            "BaseFold sumcheck round consistency failed"
        );
    }

    queries_usize
}

//return ((leaf1,leaf2),path), where leaves are queries from codewords
fn query_codeword<F: PcsField, H: Hash>(
    query: &usize,
    codeword: &Vec<F>,
    codeword_tree: &Vec<Vec<Output<H>>>,
) -> ((F, F), Vec<(Output<H>, Output<H>)>) {
    let mut p0 = *query;
    let temp = p0;
    let mut p1 = p0 ^ 1;
    if (p1 < p0) {
        p0 = p1;
        p1 = temp;
    }
    return (
        (codeword[p0], codeword[p1]),
        get_merkle_path::<H, F>(&codeword_tree, *query, true),
    );
}

fn get_table<F: PcsField>(
    poly_size: usize,
    rate: usize,
    rng: &mut ChaCha8Rng,
) -> (Vec<Vec<(F, F)>>, Vec<Vec<F>>) {
    let lg_n: usize = rate + log2_strict(poly_size);

    let now = Instant::now();

    let bytes = (F::NUM_BITS as usize).next_power_of_two() * (1 << lg_n) / 8;
    let mut dest: Vec<u8> = vec![0u8; bytes];
    rng.fill_bytes(&mut dest);

    let flat_table: Vec<F> = dest
        .par_chunks_exact((F::NUM_BITS as usize).next_power_of_two() / 8)
        .map(|chunk| from_raw_bytes::<F>(&chunk.to_vec()))
        .collect::<Vec<_>>();

    assert_eq!(flat_table.len(), 1 << lg_n);

    let mut weights: Vec<F> = flat_table
        .par_iter()
        .map(|el| F::ZERO - *el - *el)
        .collect();

    let mut scratch_space = vec![F::ZERO; weights.len()];
    BatchInverter::invert_with_external_scratch(&mut weights, &mut scratch_space);

    let mut flat_table_w_weights = flat_table
        .iter()
        .zip(weights)
        .map(|(el, w)| (*el, w))
        .collect_vec();

    let mut unflattened_table_w_weights = vec![Vec::new(); lg_n];
    let mut unflattened_table = vec![Vec::new(); lg_n];

    let mut level_weights = flat_table_w_weights[0..2].to_vec();
    reverse_index_bits_in_place(&mut level_weights);
    unflattened_table_w_weights[0] = level_weights;

    unflattened_table[0] = flat_table[0..2].to_vec();
    for i in 1..lg_n {
        unflattened_table[i] = flat_table[(1 << i)..(1 << (i + 1))].to_vec();
        let mut level = flat_table_w_weights[(1 << i)..(1 << (i + 1))].to_vec();
        reverse_index_bits_in_place(&mut level);
        unflattened_table_w_weights[i] = level;
    }

    return (unflattened_table_w_weights, unflattened_table);
}

fn get_table_aes<F: PcsField>(
    poly_size: usize,
    rate: usize,
    rng: &mut ChaCha8Rng,
) -> (Vec<Vec<(F, F)>>, Vec<Vec<F>>) {
    let lg_n: usize = rate + log2_strict(poly_size);

    let now = Instant::now();

    let mut key: [u8; 16] = [0u8; 16];
    let mut iv: [u8; 16] = [0u8; 16];
    rng.fill_bytes(&mut key);
    rng.fill_bytes(&mut iv);

    type Aes128Ctr64LE = ctr::Ctr32LE<aes::Aes128>;

    let mut cipher = Aes128Ctr64LE::new(
        GenericArray::from_slice(&key[..]),
        GenericArray::from_slice(&iv[..]),
    );

    let bytes = (F::NUM_BITS as usize).next_power_of_two() * (1 << lg_n) / 8;
    let mut dest: Vec<u8> = vec![0u8; bytes];
    cipher.apply_keystream(&mut dest[..]);

    let flat_table: Vec<F> = dest
        .par_chunks_exact((F::NUM_BITS as usize).next_power_of_two() / 8)
        .map(|chunk| from_raw_bytes::<F>(&chunk.to_vec()))
        .collect::<Vec<_>>();

    assert_eq!(flat_table.len(), 1 << lg_n);

    let mut weights: Vec<F> = flat_table
        .par_iter()
        .map(|el| F::ZERO - *el - *el)
        .collect();

    let mut scratch_space = vec![F::ZERO; weights.len()];
    BatchInverter::invert_with_external_scratch(&mut weights, &mut scratch_space);

    let mut flat_table_w_weights = flat_table
        .iter()
        .zip(weights)
        .map(|(el, w)| (*el, w))
        .collect_vec();

    let mut unflattened_table_w_weights = vec![Vec::new(); lg_n];
    let mut unflattened_table = vec![Vec::new(); lg_n];

    let mut level_weights = flat_table_w_weights[0..2].to_vec();
    reverse_index_bits_in_place(&mut level_weights);
    unflattened_table_w_weights[0] = level_weights;

    unflattened_table[0] = flat_table[0..2].to_vec();
    for i in 1..lg_n {
        unflattened_table[i] = flat_table[(1 << i)..(1 << (i + 1))].to_vec();
        let mut level = flat_table_w_weights[(1 << i)..(1 << (i + 1))].to_vec();
        reverse_index_bits_in_place(&mut level);
        unflattened_table_w_weights[i] = level;
    }

    return (unflattened_table_w_weights, unflattened_table);
}
//dimension of this table is double the size as it contains
pub fn get_table_additive_binary<F: PcsField>(
    poly_size: usize,
    rate: usize,
) -> (Vec<Vec<(F, F)>>, Vec<Vec<F>>) {
    let lg_n: usize = rate + log2_strict(poly_size);

    let now = Instant::now();

    // Create a binary subspace for the twiddle factors
    let subspace = BinarySubspace::<F>::with_dim(lg_n + 1).ok().unwrap();
    let twiddle_accesses = OnTheFlyTwiddleAccess::generate(&subspace).unwrap();

    // Generate flat table using twiddle factors
    let mut flat_table = Vec::with_capacity(1 << (lg_n));
    //1 to lg_n
    for j in 1..lg_n + 1 {
        for i in 0..(1 << j) {
            let j_t = &twiddle_accesses[lg_n - j];
            let (w_0, w_1) = j_t.get_pair(j - 1, i);
            flat_table.push((w_0, w_1));
        }
    }

    let mut weights: Vec<F> = flat_table.iter().map(|(w0, w1)| *w1 - *w0).collect();

    let mut scratch_space = vec![F::ZERO; weights.len()];
    BatchInverter::invert_with_external_scratch(&mut weights, &mut scratch_space);

    let mut flat_table_w_weights = flat_table
        .iter()
        .zip(weights)
        .map(|(el, w)| (el.0, w))
        .collect_vec();

    assert_eq!(flat_table_w_weights.len(), flat_table.len());

    let mut unflattened_table_w_weights = vec![Vec::new(); lg_n];
    let mut unflattened_table = vec![Vec::<F>::new(); lg_n];

    let mut level_weights = flat_table_w_weights[0..2].to_vec();
    reverse_index_bits_in_place(&mut level_weights);
    unflattened_table_w_weights[0] = level_weights;

    let mut unflattened_table_w_weights = vec![Vec::new(); lg_n];
    let mut unflattened_table = vec![Vec::new(); lg_n];

    unflattened_table[0] = vec![F::ZERO];
    unflattened_table_w_weights[0] = vec![(F::ZERO, F::ZERO)];
    for i in 0..(lg_n - 1) {
        unflattened_table[i + 1] = flat_table[((1 << (i + 1)) - 2)..((1 << (i + 2)) - 2)]
            .to_vec()
            .iter()
            .map(|f| f.0)
            .collect::<Vec<_>>();
        let mut level = flat_table_w_weights[((1 << (i + 1)) - 2)..((1 << (i + 2)) - 2)].to_vec();
        reverse_index_bits_in_place(&mut level);
        unflattened_table_w_weights[i + 1] = level;
    }

    return (unflattened_table_w_weights, unflattened_table);
}
