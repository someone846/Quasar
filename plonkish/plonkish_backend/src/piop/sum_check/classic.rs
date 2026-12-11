use crate::{
    piop::sum_check::{SumCheck, VirtualPolynomial},
    poly::multilinear::MultilinearPolynomial,
    util::{
        arithmetic::{BooleanHypercube, Field},
        end_timer,
        expression::{Expression, Rotation},
        parallel::par_map_collect,
        start_timer,
        transcript::{FieldTranscriptRead, FieldTranscriptWrite},
        Itertools,
    },
    Error,
};
use num_integer::Integer;
use std::{borrow::Cow, collections::HashMap, fmt::Debug, marker::PhantomData};

mod coeff;
mod eval;

pub use coeff::CoefficientsProver;
pub use eval::EvaluationsProver;

#[derive(Debug)]
pub struct ProverState<'a, F: Field + From<u64>> {
    num_vars: usize,
    expression: &'a Expression<F>,
    degree: usize,
    sum: F,
    lagranges: HashMap<i32, (usize, F)>,
    identity: F,
    eq_xys: Vec<MultilinearPolynomial<F>>,
    polys: Vec<Vec<Cow<'a, MultilinearPolynomial<F>>>>,
    challenges: &'a [F],
    buf: MultilinearPolynomial<F>,
    round: usize,
    bh: BooleanHypercube,
}

impl<'a, F: Field + From<u64>> ProverState<'a, F> {
    fn new(num_vars: usize, sum: F, virtual_poly: VirtualPolynomial<'a, F>) -> Self {
        assert!(num_vars > 0 && virtual_poly.expression.max_used_rotation_distance() <= num_vars);
        let bh = BooleanHypercube::new(num_vars);
        let lagranges = {
            let bh = bh.iter().collect_vec();
            virtual_poly
                .expression
                .used_langrange()
                .into_iter()
                .map(|i| {
                    let b = bh[i.rem_euclid(1 << num_vars) as usize];
                    (i, (b, F::ONE))
                })
                .collect()
        };
        let eq_xys = virtual_poly
            .ys
            .iter()
            .map(|y| MultilinearPolynomial::eq_xy(y))
            .collect_vec();
        let polys = virtual_poly
            .polys
            .iter()
            .map(|poly| {
                let mut polys = vec![Cow::Owned(MultilinearPolynomial::zero()); 2 * num_vars];
                polys[num_vars] = Cow::Borrowed(*poly);
                polys
            })
            .collect_vec();
        Self {
            num_vars,
            expression: virtual_poly.expression,
            degree: virtual_poly.expression.degree(),
            sum,
            lagranges,
            identity: F::ZERO,
            eq_xys,
            polys,
            challenges: virtual_poly.challenges,
            buf: MultilinearPolynomial::new(vec![F::ZERO; 1 << (num_vars - 1)]),
            round: 0,
            bh,
        }
    }

    fn size(&self) -> usize {
        1 << (self.num_vars - self.round - 1)
    }

    fn next_round(&mut self, sum: F, challenge: &F) {
        self.sum = sum;
        self.identity += F::from(1 << self.round) * challenge;
        self.lagranges.values_mut().for_each(|(b, value)| {
            if b.is_even() {
                *value *= &(F::ONE - challenge);
            } else {
                *value *= challenge;
            }
            *b >>= 1;
        });
        self.eq_xys
            .iter_mut()
            .for_each(|eq_xy| eq_xy.fix_var_in_place(challenge, &mut self.buf));
        if self.round == 0 {
            let rotation_maps = self
                .expression
                .used_rotation()
                .into_iter()
                .filter_map(|rotation| {
                    (rotation != Rotation::cur())
                        .then(|| (rotation, self.bh.rotation_map(rotation)))
                })
                .collect::<HashMap<_, _>>();
            for query in self.expression.used_query() {
                if query.rotation() != Rotation::cur() {
                    let poly = &self.polys[query.poly()][self.num_vars];
                    let mut rotated = MultilinearPolynomial::new(par_map_collect(
                        &rotation_maps[&query.rotation()],
                        |b| poly[*b],
                    ));
                    rotated.fix_var_in_place(challenge, &mut self.buf);
                    self.polys[query.poly()]
                        [(query.rotation().0 + self.num_vars as i32) as usize] =
                        Cow::Owned(rotated);
                }
            }
            self.polys.iter_mut().for_each(|polys| {
                polys[self.num_vars] = Cow::Owned(polys[self.num_vars].fix_var(challenge));
            });
        } else {
            self.polys.iter_mut().for_each(|polys| {
                polys.iter_mut().for_each(|poly| {
                    if !poly.is_zero() {
                        poly.to_mut().fix_var_in_place(challenge, &mut self.buf);
                    }
                });
            });
        }
        self.round += 1;
        self.bh = BooleanHypercube::new(self.num_vars - self.round);
    }

    fn into_evals(self) -> Vec<F> {
        assert_eq!(self.round, self.num_vars);
        self.polys
            .iter()
            .map(|polys| polys[self.num_vars][0])
            .collect()
    }
}

pub trait ClassicSumCheckProver<F: Field + From<u64>>: Clone + Debug {
    type RoundMessage: ClassicSumCheckRoundMessage<F>;

    fn new(state: &ProverState<F>) -> Self;

    fn prove_round(&self, state: &ProverState<F>) -> Self::RoundMessage;
}

pub trait ClassicSumCheckRoundMessage<F: Field + From<u64>>: Sized + Debug {
    type Auxiliary: Default;

    fn from_gpu_evaluations(_evals: Vec<F>, _claim: F) -> Result<Self, Error> {
        Err(Error::InvalidSumcheck("GPU round-message format is unsupported".into()))
    }

    fn write(&self, transcript: &mut impl FieldTranscriptWrite<F>) -> Result<(), Error>;

    fn read(degree: usize, transcript: &mut impl FieldTranscriptRead<F>) -> Result<Self, Error>;

    fn sum(&self) -> F;

    fn auxiliary(_degree: usize) -> Self::Auxiliary {
        Default::default()
    }

    fn evaluate(&self, aux: &Self::Auxiliary, challenge: &F) -> F;

    fn verify_consistency(
        degree: usize,
        mut sum: F,
        msgs: &[Self],
        challenges: &[F],
    ) -> Result<F, Error> {
        let aux = Self::auxiliary(degree);
        for (round, (msg, challenge)) in msgs.iter().zip(challenges.iter()).enumerate() {
            if sum != msg.sum() {
                let msg = if round == 0 {
                    format!("Expect sum {sum:?} but get {:?}", msg.sum())
                } else {
                    format!("Consistency failure at round {round}")
                };
                return Err(Error::InvalidSumcheck(msg));
            }
            sum = msg.evaluate(&aux, challenge);
        }
        Ok(sum)
    }
}

#[derive(Clone, Debug)]
pub struct ClassicSumCheck<P>(PhantomData<P>);

impl<P> ClassicSumCheck<P> {
    /// Write both round polynomials before sampling their common challenge.
    pub(crate) fn prove_shared_pair<F: Field + From<u64>>(
        num_vars: usize,
        polys: [VirtualPolynomial<'_, F>; 2],
        sums: [F; 2],
        transcript: &mut impl FieldTranscriptWrite<F>,
    ) -> Result<(Vec<F>, [F; 2]), Error>
    where
        P: ClassicSumCheckProver<F>,
    {
        if let Some(result) = crate::pcs::multilinear::quasar_gpu::sumcheck_shared_pair::<F, P::RoundMessage>(
            num_vars, &polys, sums, transcript,
        ) {
            return result;
        }
        let [left, right] = polys;
        let mut states = [ProverState::new(num_vars, sums[0], left),
                          ProverState::new(num_vars, sums[1], right)];
        assert_eq!(states[0].degree, states[1].degree);
        let auxiliary = P::RoundMessage::auxiliary(states[0].degree);
        let provers = states.each_ref().map(P::new);
        let mut point = Vec::with_capacity(num_vars);
        for _ in 0..num_vars {
            let messages = [provers[0].prove_round(&states[0]), provers[1].prove_round(&states[1])];
            for msg in &messages {
                msg.write(transcript)?;
            }
            let coin = transcript.squeeze_challenge();
            point.push(coin);
            for (state, message) in states.iter_mut().zip(messages) {
                state.next_round(message.evaluate(&auxiliary, &coin), &coin);
            }
        }
        Ok((point, states.map(|state| state.sum)))
    }

    pub(crate) fn verify_shared_pair<F: Field + From<u64>>(
        num_vars: usize,
        degree: usize,
        mut sums: [F; 2],
        transcript: &mut impl FieldTranscriptRead<F>,
    ) -> Result<(Vec<F>, [F; 2]), Error>
    where
        P: ClassicSumCheckProver<F>,
    {
        let auxiliary = P::RoundMessage::auxiliary(degree);
        let mut point = Vec::with_capacity(num_vars);
        for _ in 0..num_vars {
            let messages = [P::RoundMessage::read(degree, transcript)?,
                            P::RoundMessage::read(degree, transcript)?];
            if messages.iter().zip(sums).any(|(msg, sum)| msg.sum() != sum) {
                return Err(Error::InvalidSumcheck("Quasar D3 paired sumcheck mismatch".into()));
            }
            let coin = transcript.squeeze_challenge();
            point.push(coin);
            sums = messages.map(|msg| msg.evaluate(&auxiliary, &coin));
        }
        Ok((point, sums))
    }

    pub(crate) fn verify_online<F: Field + From<u64>>(
        num_vars: usize,
        degree: usize,
        mut sum: F,
        transcript: &mut impl FieldTranscriptRead<F>,
    ) -> Result<(F, Vec<F>), Error>
    where
        P: ClassicSumCheckProver<F>,
    {
        let auxiliary = P::RoundMessage::auxiliary(degree);
        let mut point = Vec::with_capacity(num_vars);
        for _ in 0..num_vars {
            let message = P::RoundMessage::read(degree, transcript)?;
            if message.sum() != sum {
                return Err(Error::InvalidSumcheck("Quasar D3 batch endpoint sum mismatch".into()));
            }
            let coin = transcript.squeeze_challenge();
            point.push(coin);
            sum = message.evaluate(&auxiliary, &coin);
        }
        Ok((sum, point))
    }
}

impl<F, P> SumCheck<F> for ClassicSumCheck<P>
where
    F: Field + From<u64>,
    P: ClassicSumCheckProver<F>,
{
    type ProverParam = ();
    type VerifierParam = ();

    fn prove(
        _: &Self::ProverParam,
        num_vars: usize,
        virtual_poly: VirtualPolynomial<F>,
        sum: F,
        transcript: &mut impl FieldTranscriptWrite<F>,
    ) -> Result<(Vec<F>, Vec<F>), Error> {
        if let Some(result) = crate::pcs::multilinear::quasar_gpu::sumcheck::<F, P::RoundMessage>(
            num_vars, virtual_poly.expression, &virtual_poly.polys,
            virtual_poly.challenges, virtual_poly.ys, sum, transcript,
        ) { return result; }
        let _timer = start_timer(|| {
            let degree = virtual_poly.expression.degree();
            format!("sum_check_prove-{num_vars}-{degree}")
        });

        let mut state = ProverState::new(num_vars, sum, virtual_poly);
        let mut challenges = Vec::with_capacity(num_vars);
        let prover = P::new(&state);
        let aux = P::RoundMessage::auxiliary(state.degree);

        for round in 0..num_vars {
            let timer = start_timer(|| format!("sum_check_prove_round-{round}"));
            let msg = prover.prove_round(&state);
            end_timer(timer);
            msg.write(transcript)?;

            let challenge = transcript.squeeze_challenge();
            challenges.push(challenge);

            let timer = start_timer(|| format!("sum_check_next_round-{round}"));
            state.next_round(msg.evaluate(&aux, &challenge), &challenge);
            end_timer(timer);
        }

        Ok((challenges, state.into_evals()))
    }

    fn verify(
        _: &Self::VerifierParam,
        num_vars: usize,
        degree: usize,
        sum: F,
        transcript: &mut impl FieldTranscriptRead<F>,
    ) -> Result<(F, Vec<F>), Error> {
        let (msgs, challenges) = {
            let mut msgs = Vec::with_capacity(num_vars);
            let mut challenges = Vec::with_capacity(num_vars);
            for _ in 0..num_vars {
                msgs.push(P::RoundMessage::read(degree, transcript)?);
                challenges.push(transcript.squeeze_challenge());
            }
            (msgs, challenges)
        };

        Ok((
            P::RoundMessage::verify_consistency(degree, sum, &msgs, &challenges)?,
            challenges,
        ))
    }
}
