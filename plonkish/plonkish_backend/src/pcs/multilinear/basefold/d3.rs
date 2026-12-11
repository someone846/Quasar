//! Quasar D3 Step 6(b), using the native coefficient-basis RFC.
use super::*;
use crate::util::{merkle_multiproof as mp, transcript::UniformIndexTranscript};

pub(crate) type MerkleTree<H> = Vec<Vec<Output<H>>>;

pub(crate) fn diagonal_trees<F: PcsField, H: Hash>(
    pp: &BasefoldProverParams<F>,
) -> Vec<MerkleTree<H>> {
    pp.table_w_weights
        .iter()
        .rev()
        .take(pp.num_rounds)
        .map(|level| {
            let leaves = level
                .par_iter()
                .map(|&(x, _)| mp::hash_fields::<F, H>([x]))
                .collect();
            super::super::quasar::merkelize_from_leaves::<H>(leaves)
        })
        .collect()
}

fn root<H: Hash>(tree: &MerkleTree<H>) -> &Output<H> {
    &tree.last().unwrap()[0]
}

fn reject(reason: &str) -> Error {
    Error::InvalidPcsOpen(format!("Quasar D3 fold: {reason}"))
}

pub(crate) fn read_online_commitments<F: PcsField, H: Hash>(
    tr: &mut impl TranscriptRead<Output<H>, F>,
) -> Result<Vec<BasefoldCommitment<F, H>>, Error> {
    let roots = tr.read_commitments(4)?;
    let packed_root = tr.read_commitment()?;
    if roots.iter().any(|root| root != &packed_root) {
        return Err(reject("inconsistent repeated packed root"));
    }
    Ok(roots
        .into_iter()
        .map(|root| {
            let mut commitment = BasefoldCommitment::from_root(root);
            commitment.batch_root = Some(packed_root.clone());
            commitment
        })
        .collect())
}

fn path_indices(starts: &[usize], round: usize) -> Vec<usize> {
    mp::indices(starts.iter().map(|i| i >> (round + 1)))
}

fn read_pairs<F: PcsField, H: Hash>(
    tree_root: &Output<H>,
    positions: &[usize],
    leaf_count: usize,
    width: usize,
    tr: &mut impl TranscriptRead<Output<H>, F>,
) -> Result<Vec<Vec<F>>, Error> {
    let pairs = positions
        .iter()
        .map(|_| tr.read_field_elements(width))
        .collect::<Result<Vec<_>, _>>()?;
    let leaves = positions
        .iter()
        .copied()
        .zip(
            pairs
                .iter()
                .map(|values| mp::hash_fields::<F, H>(values.iter().copied())),
        )
        .collect();
    mp::read::<F, H>(tree_root, leaf_count, leaves, tr)?;
    Ok(pairs)
}

pub(crate) fn open<F: PcsField, H: Hash>(
    pp: &BasefoldProverParams<F>,
    comms: &[&BasefoldCommitment<F, H>],
    coefficients: &[F],
    point: &[F],
    mut running: F,
    diagonals: &[MerkleTree<H>],
    tr: &mut (impl TranscriptWrite<Output<H>, F> + UniformIndexTranscript),
) -> Result<(), Error> {
    let n = 1 << (pp.num_vars + pp.log_rate);
    let initial = Type1Polynomial {
        poly: (0..n)
            .into_par_iter()
            .map(|i| {
                comms
                    .iter()
                    .zip(coefficients)
                    .map(|(comm, &weight)| comm.codeword.poly[i] * weight)
                    .sum()
            })
            .collect(),
    };
    let mut message = Type1Polynomial {
        poly: (0..1 << pp.num_vars)
            .into_par_iter()
            .map(|i| {
                comms
                    .iter()
                    .zip(coefficients)
                    .map(|(comm, &weight)| comm.bh_evals.poly[i] * weight)
                    .sum()
            })
            .collect(),
    };
    let native_point = point.iter().rev().copied().collect_vec();
    let mut equality = Type1Polynomial {
        poly: build_eq_x_r_vec(&native_point).unwrap(),
    };
    let mut polynomial = sum_check_first_round(&mut equality, &mut message);
    let mut oracles = Vec::with_capacity(pp.num_rounds);
    let mut trees = Vec::with_capacity(pp.num_rounds - 1);
    for i in 0..pp.num_rounds {
        if polynomial[0].double() + polynomial[1] + polynomial[2] != running {
            return Err(reject("round polynomial does not match incoming claim"));
        }
        tr.write_field_elements(&polynomial)?;
        let coin = tr.squeeze_challenge();
        running = degree_2_eval(&polynomial, coin);
        polynomial = sum_check_challenge_round(&mut equality, &mut message, coin);
        let oracle = basefold_one_round_by_interpolation_weights(
            &pp.table_w_weights,
            i,
            oracles.last().unwrap_or(&initial),
            coin,
            pp.num_vars,
            pp.log_rate,
            pp.code_type.clone(),
        );
        if i + 1 < pp.num_rounds {
            let tree = merkelize::<F, H>(&oracle);
            tr.write_commitment(root::<H>(&tree))?;
            trees.push(tree);
        }
        oracles.push(oracle);
    }

    // This profile stops at the repetition code. The terminal word and its
    // one-element Boolean message are sent in full before any query coins.
    let terminal = &oracles.last().unwrap().poly;
    if terminal.iter().any(|&v| v != message.poly[0])
        || running != message.poly[0] * equality.poly[0]
    {
        return Err(reject(
            "terminal word or residual claim does not match the message",
        ));
    }
    tr.write_field_elements(terminal)?;
    tr.write_field_element(&message.poly[0])?;
    let starts = (0..pp.num_verifier_queries)
        .map(|_| tr.squeeze_index(n))
        .collect_vec();

    for (round, diagonal_tree) in diagonals.iter().enumerate() {
        let positions = path_indices(&starts, round);
        if round == 0 {
            for (group, packed_root) in collect_batch_groups::<F, H>(comms) {
                let first = comms[group[0]];
                for &i in &positions {
                    for &j in &group {
                        tr.write_field_elements(&comms[j].codeword.poly[2 * i..2 * i + 2])?;
                    }
                }
                let tree = if packed_root.is_some() {
                    &first.batch_codeword_tree
                } else {
                    &first.codeword_tree
                };
                mp::write::<F, H>(tree, &positions, tr)?;
            }
        } else {
            for &i in &positions {
                tr.write_field_elements(&oracles[round - 1].poly[2 * i..2 * i + 2])?;
            }
            mp::write::<F, H>(&trees[round - 1], &positions, tr)?;
        }
        let level = &pp.table_w_weights[pp.table_w_weights.len() - 1 - round];
        for &i in &positions {
            tr.write_field_element(&level[i].0)?;
        }
        mp::write::<F, H>(diagonal_tree, &positions, tr)?;
    }
    Ok(())
}

pub(crate) fn verify<F: PcsField, H: Hash>(
    vp: &BasefoldVerifierParams<F>,
    comms: &[&BasefoldCommitment<F, H>],
    coefficients: &[F],
    point: &[F],
    mut running: F,
    diagonal_roots: &[Output<H>],
    tr: &mut (impl TranscriptRead<Output<H>, F> + UniformIndexTranscript),
) -> Result<(), Error> {
    let n = 1 << (vp.num_vars + vp.log_rate);
    let mut coins = Vec::with_capacity(vp.num_rounds);
    let mut roots = Vec::with_capacity(vp.num_rounds - 1);
    for round in 0..vp.num_rounds {
        let polynomial = tr.read_field_elements(3)?;
        if polynomial[0].double() + polynomial[1] + polynomial[2] != running {
            return Err(reject("sumcheck endpoint mismatch"));
        }
        let coin = tr.squeeze_challenge();
        running = degree_2_eval(&polynomial, coin);
        coins.push(coin);
        if round + 1 < vp.num_rounds {
            roots.push(tr.read_commitment()?);
        }
    }
    let terminal = tr.read_field_elements(1 << vp.log_rate)?;
    let message = tr.read_field_element()?;
    if terminal.iter().any(|&v| v != message)
        || running != message * eq_xy_eval(point, &coins.iter().rev().copied().collect_vec())
    {
        return Err(reject("terminal encoding or residual sum mismatch"));
    }

    let starts = (0..vp.num_verifier_queries)
        .map(|_| tr.squeeze_index(n))
        .collect_vec();
    let mut previous: Option<(Vec<usize>, Vec<F>)> = None;
    for (round, diagonal_root) in diagonal_roots.iter().enumerate() {
        let positions = path_indices(&starts, round);
        let leaf_count = n >> (round + 1);
        let mut siblings = vec![[F::ZERO; 2]; positions.len()];
        if round == 0 {
            for (group, packed_root) in collect_batch_groups::<F, H>(comms) {
                let first = comms[group[0]];
                let root = packed_root
                    .as_ref()
                    .unwrap_or_else(|| root::<H>(&first.codeword_tree));
                let pairs = read_pairs::<F, H>(root, &positions, leaf_count, 2 * group.len(), tr)?;
                for (combined, values) in siblings.iter_mut().zip(pairs) {
                    for (&j, pair) in group.iter().zip(values.chunks_exact(2)) {
                        combined[0] += coefficients[j] * pair[0];
                        combined[1] += coefficients[j] * pair[1];
                    }
                }
            }
        } else {
            let pairs = read_pairs::<F, H>(&roots[round - 1], &positions, leaf_count, 2, tr)?;
            for (combined, values) in siblings.iter_mut().zip(pairs) {
                combined.copy_from_slice(&values);
            }
        }
        if let Some((old_positions, folded)) = previous {
            for (index, value) in old_positions.into_iter().zip(folded) {
                let pair = siblings[positions.binary_search(&(index >> 1)).unwrap()];
                if pair[index & 1] != value {
                    return Err(reject("sampled path mismatch"));
                }
            }
        }
        let diagonals = read_pairs::<F, H>(diagonal_root, &positions, leaf_count, 1, tr)?;
        let level = &vp.table_w_weights[vp.table_w_weights.len() - 1 - round];
        let mut folded = Vec::with_capacity(positions.len());
        for ((&i, pair), value) in positions.iter().zip(siblings).zip(diagonals) {
            let (x, inverse) = level[i];
            if x != value[0] {
                return Err(reject("queried folding diagonal differs from index"));
            }
            folded.push(interpolate2_weights(
                [(x, pair[0]), (-x, pair[1])],
                inverse,
                coins[round],
            ));
        }
        previous = Some((positions, folded));
    }
    let (positions, folded) = previous.unwrap();
    if positions
        .into_iter()
        .zip(folded)
        .any(|(i, v)| terminal[i] != v)
    {
        return Err(reject("sampled terminal path mismatch"));
    }
    Ok(())
}
