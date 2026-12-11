//! Sorted frontier Merkle multiproofs. Query order and multiplicity are kept by
//! callers; only transmitted leaves and shared authentication siblings deduplicate.
use crate::{
    util::{
        hash::{Hash, Output},
        pcs_field::PcsField,
        transcript::{TranscriptRead, TranscriptWrite},
    },
    Error,
};
use sha3::digest::FixedOutput;
use std::collections::BTreeMap;

pub fn indices(values: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let mut values: Vec<_> = values.into_iter().collect();
    values.sort_unstable();
    values.dedup();
    values
}

pub fn hash_fields<F: PcsField, H: Hash>(values: impl IntoIterator<Item = F>) -> Output<H> {
    let mut h = H::new();
    for value in values {
        h.update_field_element(&value);
    }
    h.finalize_fixed()
}

fn hash_pair<H: Hash>(left: &Output<H>, right: &Output<H>) -> Output<H> {
    if H::HYPERFOLD_MERKLE {
        let mut bytes = [0; 65];
        bytes[0] = 1;
        bytes[1..33].copy_from_slice(left);
        bytes[33..].copy_from_slice(right);
        return H::digest(bytes);
    }
    let mut h = H::new();
    h.update(left);
    h.update(right);
    h.finalize_fixed()
}

pub fn write<F: PcsField, H: Hash>(
    tree: &[Vec<Output<H>>],
    leaves: &[usize],
    transcript: &mut impl TranscriptWrite<Output<H>, F>,
) -> Result<(), Error> {
    write_with::<F, H, _>(tree, leaves, transcript, |digest| digest)
}

pub(crate) fn write_with<F: PcsField, H: Hash, D>(
    tree: &[Vec<D>],
    leaves: &[usize],
    transcript: &mut impl TranscriptWrite<Output<H>, F>,
    digest: impl Fn(&D) -> &Output<H>,
) -> Result<(), Error> {
    let mut frontier = indices(leaves.iter().copied());
    if tree.is_empty()
        || frontier.is_empty()
        || !tree[0].len().is_power_of_two()
        || *frontier.last().unwrap() >= tree[0].len()
        || tree.len() != tree[0].len().trailing_zeros() as usize + 1
    {
        return Err(Error::InvalidPcsOpen(
            "invalid multiproof dimensions".into(),
        ));
    }
    for nodes in tree.iter().take(tree.len() - 1) {
        for &index in &frontier {
            if frontier.binary_search(&(index ^ 1)).is_err() {
                transcript.write_commitment(digest(&nodes[index ^ 1]))?;
            }
        }
        frontier = indices(frontier.into_iter().map(|i| i >> 1));
    }
    Ok(())
}

pub fn read<F: PcsField, H: Hash>(
    root: &Output<H>,
    leaf_count: usize,
    leaves: Vec<(usize, Output<H>)>,
    transcript: &mut impl TranscriptRead<Output<H>, F>,
) -> Result<(), Error> {
    let count = leaves.len();
    let mut frontier: BTreeMap<_, _> = leaves.into_iter().collect();
    if !leaf_count.is_power_of_two()
        || count == 0
        || frontier.len() != count
        || *frontier.keys().next_back().unwrap() >= leaf_count
    {
        return Err(Error::InvalidPcsOpen("invalid multiproof leaves".into()));
    }
    for _ in 0..leaf_count.trailing_zeros() {
        let mut parents = BTreeMap::new();
        for (&index, hash) in &frontier {
            if index & 1 == 1 && frontier.contains_key(&(index ^ 1)) {
                continue;
            }
            let sibling = match frontier.get(&(index ^ 1)) {
                Some(hash) => hash.clone(),
                None => transcript.read_commitment()?,
            };
            let parent = if index & 1 == 0 {
                hash_pair::<H>(hash, &sibling)
            } else {
                hash_pair::<H>(&sibling, hash)
            };
            parents.insert(index >> 1, parent);
        }
        frontier = parents;
    }
    if frontier.get(&0) != Some(root) {
        return Err(Error::InvalidPcsOpen(
            "Merkle multiproof root mismatch".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::{
        hash::Blake3 as H,
        new_fields::Mersenne127 as F,
        transcript::{Blake3Transcript, InMemoryTranscript},
    };
    use std::io::Cursor;
    type Tr = Blake3Transcript<Cursor<Vec<u8>>>;

    #[test]
    fn subsets_duplicates_and_corrupted_frontiers() {
        for log in 0..=5 {
            let mut tree = vec![(0..1 << log)
                .map(|i| hash_fields::<F, H>([F::from(i as u64)]))
                .collect::<Vec<_>>()];
            while tree.last().unwrap().len() > 1 {
                tree.push(
                    tree.last()
                        .unwrap()
                        .chunks(2)
                        .map(|p| hash_pair::<H>(&p[0], &p[1]))
                        .collect(),
                );
            }
            for requested in [
                vec![0, 0],
                vec![0, (1 << log) - 1, 0],
                (0..1 << log).collect(),
            ] {
                let mut writer = Tr::new(());
                write::<F, H>(&tree, &requested, &mut writer).unwrap();
                let proof = writer.into_proof();
                let leaves = indices(requested)
                    .into_iter()
                    .map(|i| (i, tree[0][i].clone()))
                    .collect::<Vec<_>>();
                let root = &tree.last().unwrap()[0];
                read::<F, H>(
                    root,
                    1 << log,
                    leaves.clone(),
                    &mut Tr::from_proof((), &proof),
                )
                .unwrap();
                let mut wrong = leaves.clone();
                wrong[0].1[0] ^= 1;
                assert!(
                    read::<F, H>(root, 1 << log, wrong, &mut Tr::from_proof((), &proof)).is_err()
                );
                if !proof.is_empty() {
                    let mut damaged = proof.clone();
                    damaged[0] ^= 1;
                    assert!(read::<F, H>(
                        root,
                        1 << log,
                        leaves.clone(),
                        &mut Tr::from_proof((), &damaged)
                    )
                    .is_err());
                    assert!(read::<F, H>(
                        root,
                        1 << log,
                        leaves,
                        &mut Tr::from_proof((), &proof[..proof.len() - 1])
                    )
                    .is_err());
                }
            }
        }
    }
}
