//! Quasar's opt-in GPU prover backend. The proof system and transcript remain
//! those in `quasar.rs`; this module replaces their large arithmetic kernels.
//!
//! A scope is local to its calling thread. Explicit `inherit` calls propagate it
//! to Rayon jobs; unrelated CPU provers never acquire a process-global backend.
//! CUDA errors abort the GPU operation rather than silently timing CPU fallback.
use crate::util::pcs_field::PcsField;
use crate::{
    piop::sum_check::{classic::ClassicSumCheckRoundMessage, VirtualPolynomial},
    poly::{multilinear::MultilinearPolynomial, Polynomial},
    util::{
        arithmetic::{Field},
        expression::{CommonPolynomial, Expression, Rotation},
        hash::{Blake2s, Hash, Output},
        new_fields::Mersenne127 as F,
        transcript::FieldTranscriptWrite,
    },
    Error,
};
use std::{
    any::TypeId,
    cell::RefCell,
    collections::BTreeMap,
    ffi::{c_void, CStr},
    mem::ManuallyDrop,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::{Arc, Mutex},
    time::Instant,
};

#[derive(Clone, Debug)]
pub enum VectorOp<'a> {
    Wht(&'a [F]),
    BitReverse(&'a [F]),
    Tensor {
        point: &'a [F],
        hadamard: bool,
    },
    Mle {
        values: &'a [F],
        point: &'a [F],
    },
    Rows {
        values: &'a [F],
        rows: usize,
        a: &'a [F],
        b: &'a [F],
    },
    Endpoint {
        message: &'a [F],
        coefficients: &'a [F],
        rate: usize,
    },
    Interpolate(&'a [F]),
    Encode {
        coefficients: &'a [F],
        table: &'a [Vec<F>],
        log_rate: usize,
    },
    Fold {
        values: &'a [F],
        weights: &'a [(F, F)],
        challenge: F,
    },
    NativeSumcheck {
        eq: &'a [F],
        values: &'a [F],
        challenge: Option<F>,
    },
    LinearCombination {
        values: &'a [&'a [F]],
        scalars: &'a [F],
    },
}

pub type Digest = [u8; 32];
pub type DigestTree = Vec<Vec<Digest>>;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Instruction {
    /// 0: load table, 1: constant, 2: add, 3: multiply, 4: negate.
    pub code: u32,
    pub index: u32,
}

pub trait SumcheckSession: Send {
    /// Evaluations at 0,1,...,degree; witness tables remain on the device.
    fn round(&mut self, degree: usize) -> Result<Vec<F>, String>;
    fn bind(&mut self, challenge: F) -> Result<(), String>;
    fn finish(&mut self) -> Result<Vec<F>, String>;
}

#[derive(Clone, Debug, Default)]
pub struct KernelStats {
    pub calls: u64,
    pub wall_ms: f64,
}

pub trait ProverBackend: Send + Sync {
    fn vector(&self, op: VectorOp<'_>) -> Result<Vec<F>, String>;
    fn tree(&self, rows: &[&[F]], leaf_width: usize) -> Result<DigestTree, String>;
    fn upper_tree(&self, leaves: &[Digest]) -> Result<DigestTree, String>;
    fn sumcheck(
        &self,
        tables: &[&[F]],
        eq_points: &[&[F]],
        num_vars: usize,
        instructions: &[Instruction],
        constants: &[F],
    ) -> Result<Box<dyn SumcheckSession>, String>;
    fn stats(&self) -> BTreeMap<String, KernelStats> {
        BTreeMap::new()
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<Arc<dyn ProverBackend>>> = RefCell::new(None);
}

pub fn current() -> Option<Arc<dyn ProverBackend>> {
    ACTIVE.with(|active| active.borrow().clone())
}

pub fn enabled<T: Field>() -> bool {
    TypeId::of::<T>() == TypeId::of::<F>() && current().is_some()
}

pub fn merge_polynomials<T: PcsField>(
    polys: &[&MultilinearPolynomial<T>],
    point_count: usize,
    terms: &[(usize, usize, T)],
) -> Option<Vec<MultilinearPolynomial<T>>> {
    if !enabled::<T>() {
        return None;
    }
    Some(
        (0..point_count)
            .map(|point| {
                let selected = terms
                    .iter()
                    .filter(|(_, p, _)| *p == point)
                    .collect::<Vec<_>>();
                if selected.is_empty() {
                    return MultilinearPolynomial::zero();
                }
                let values = selected
                    .iter()
                    .map(|(poly, _, _)| polys[*poly].evals())
                    .collect::<Vec<_>>();
                let scalars = selected
                    .iter()
                    .map(|(_, _, scalar)| *scalar)
                    .collect::<Vec<_>>();
                MultilinearPolynomial::new(linear_combination(&values, &scalars).unwrap())
            })
            .collect(),
    )
}

struct Restore(Option<Arc<dyn ProverBackend>>);
impl Drop for Restore {
    fn drop(&mut self) {
        ACTIVE.with(|active| *active.borrow_mut() = self.0.take());
    }
}

pub fn inherit<T>(backend: &Option<Arc<dyn ProverBackend>>, f: impl FnOnce() -> T) -> T {
    let previous = ACTIVE.with(|active| active.replace(backend.clone()));
    let _restore = Restore(previous);
    f()
}

#[derive(Debug)]
struct DeviceFailure(String);

fn checked<T>(value: Result<T, String>) -> T {
    value.unwrap_or_else(|error| std::panic::panic_any(DeviceFailure(error)))
}

/// Executes a complete commit/open operation, preserving a fallible public API.
pub fn with_backend<T>(backend: Arc<dyn ProverBackend>, f: impl FnOnce() -> T) -> Result<T, Error> {
    match catch_unwind(AssertUnwindSafe(|| inherit(&Some(backend), f))) {
        Ok(result) => Ok(result),
        Err(payload) => match payload.downcast::<DeviceFailure>() {
            Ok(error) => Err(Error::InvalidPcsOpen(format!("Quasar GPU: {}", error.0))),
            Err(payload) => resume_unwind(payload),
        },
    }
}

fn fields<T: Field>(values: &[T]) -> Option<&[F]> {
    if TypeId::of::<T>() != TypeId::of::<F>() {
        return None;
    }
    // TypeId proves T is exactly F, including layout and validity invariants.
    Some(unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len()) })
}

fn owned<T: Field>(values: Vec<F>) -> Vec<T> {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<F>());
    let mut values = ManuallyDrop::new(values);
    unsafe { Vec::from_raw_parts(values.as_mut_ptr().cast(), values.len(), values.capacity()) }
}

pub fn wht<T: Field>(values: &mut [T]) -> bool {
    let Some((backend, input)) = current().zip(fields(values)) else {
        return false;
    };
    let output = owned::<T>(checked(backend.vector(VectorOp::Wht(input))));
    values.copy_from_slice(&output);
    true
}

pub fn tensor<T: Field>(point: &[T], hadamard: bool) -> Option<Vec<T>> {
    let (backend, point) = current().zip(fields(point))?;
    Some(owned(checked(
        backend.vector(VectorOp::Tensor { point, hadamard }),
    )))
}

pub fn mle<T: Field>(values: &[T], point: &[T]) -> Option<T> {
    let (backend, values) = current().zip(fields(values))?;
    let output: Vec<T> = owned(checked(backend.vector(VectorOp::Mle {
        values,
        point: fields(point)?,
    })));
    Some(output[0])
}

pub fn row_combine<T: PcsField>(
    values: &[T],
    rows: usize,
    a: &[T],
    b: &[T],
) -> Option<(Vec<T>, Vec<T>)> {
    let (backend, values) = current().zip(fields(values))?;
    let mut output: Vec<T> = owned(checked(backend.vector(VectorOp::Rows {
        values,
        rows,
        a: fields(a)?,
        b: fields(b)?,
    })));
    let second = output.split_off(output.len() / 2);
    Some((output, second))
}

pub fn endpoint<T: PcsField>(
    message: &[T],
    coefficients: &[Vec<T>],
) -> Option<(Vec<MultilinearPolynomial<T>>, Vec<T>)> {
    let (backend, message) = current().zip(fields(message))?;
    let flat = coefficients
        .iter()
        .flat_map(|v| fields(v).unwrap().iter().copied())
        .collect::<Vec<_>>();
    let mut output: Vec<T> = owned(checked(backend.vector(VectorOp::Endpoint {
        message,
        coefficients: &flat,
        rate: coefficients.len() + 1,
    })));
    let middle = output.split_off(message.len() * (coefficients.len() + 1));
    let blocks = output
        .chunks(message.len())
        .map(|v| MultilinearPolynomial::new(v.to_vec()))
        .collect();
    Some((blocks, middle))
}

pub fn interpolate<T: PcsField>(values: &[T]) -> Option<(Vec<T>, Vec<T>)> {
    let (backend, values) = current().zip(fields(values))?;
    let mut output: Vec<T> = owned(checked(backend.vector(VectorOp::Interpolate(values))));
    let reversed = output.split_off(values.len());
    Some((output, reversed))
}

pub fn bit_reverse<T: PcsField>(values: &[T]) -> Option<Vec<T>> {
    let (backend, values) = current().zip(fields(values))?;
    Some(owned(checked(backend.vector(VectorOp::BitReverse(values)))))
}

pub fn encode<T: PcsField>(
    coefficients: &[T],
    table: &[Vec<T>],
    log_rate: usize,
    code_type: &str,
) -> Option<Vec<T>> {
    let (backend, coefficients) = current().zip(fields(coefficients))?;
    assert!(
        matches!(code_type, "random" | "random_explicit"),
        "GPU BaseFold currently requires Quasar's random foldable domain"
    );
    // fields(coefficients) already proved T == F, hence Vec<T> == Vec<F>.
    let table = unsafe { std::slice::from_raw_parts(table.as_ptr().cast::<Vec<F>>(), table.len()) };
    Some(owned(checked(backend.vector(VectorOp::Encode {
        coefficients,
        table,
        log_rate,
    }))))
}

pub fn fold<T: PcsField>(values: &[T], weights: &[(T, T)], challenge: T) -> Option<Vec<T>> {
    let (backend, values) = current().zip(fields(values))?;
    let weights = weights
        .iter()
        .map(|&(a, b)| (fields(&[a]).unwrap()[0], fields(&[b]).unwrap()[0]))
        .collect::<Vec<_>>();
    Some(owned(checked(backend.vector(VectorOp::Fold {
        values,
        weights: &weights,
        challenge: fields(&[challenge])?[0],
    }))))
}

pub fn native_sumcheck<T: PcsField>(
    eq: &mut Vec<T>,
    values: &mut Vec<T>,
    challenge: Option<T>,
) -> Option<Vec<T>> {
    let (backend, input) = current().zip(fields(values))?;
    let challenge = challenge.map(|c| fields(&[c]).unwrap()[0]);
    let mut output: Vec<T> = owned(checked(backend.vector(VectorOp::NativeSumcheck {
        eq: fields(eq)?,
        values: input,
        challenge,
    })));
    let coeffs = output.split_off(output.len() - 3);
    let other = output.split_off(output.len() / 2);
    *eq = output;
    *values = other;
    Some(coeffs)
}

pub fn linear_combination<T: Field>(values: &[&[T]], scalars: &[T]) -> Option<Vec<T>> {
    let (backend, scalars) = current().zip(fields(scalars))?;
    assert_eq!(values.len(), scalars.len());
    // A batched opening can claim the same committed polynomial at several
    // points. Combine its weights before staging/uploading the large array.
    let mut unique_values = Vec::<&[F]>::new();
    let mut unique_scalars = Vec::<F>::new();
    for (values, scalar) in values.iter().zip(scalars) {
        let values = fields(values)?;
        if let Some(index) = unique_values.iter().position(|v| std::ptr::eq(*v, values)) {
            unique_scalars[index] += scalar;
        } else {
            unique_values.push(values);
            unique_scalars.push(*scalar);
        }
    }
    Some(owned(checked(backend.vector(
        VectorOp::LinearCombination {
            values: &unique_values,
            scalars: &unique_scalars,
        },
    ))))
}

fn hashes<H: Hash>(tree: DigestTree) -> Vec<Vec<Output<H>>> {
    assert_eq!(TypeId::of::<H>(), TypeId::of::<Blake2s>());
    tree.into_iter()
        .map(|level| {
            level
                .into_iter()
                .map(|v| Output::<H>::clone_from_slice(&v))
                .collect()
        })
        .collect()
}

pub fn merkle<T: PcsField, H: Hash>(
    rows: &[&[T]],
    leaf_width: usize,
) -> Option<Vec<Vec<Output<H>>>> {
    if TypeId::of::<H>() != TypeId::of::<Blake2s>() {
        return None;
    }
    let backend = current()?;
    let rows = rows.iter().map(|v| fields(v)).collect::<Option<Vec<_>>>()?;
    Some(hashes::<H>(checked(backend.tree(&rows, leaf_width))))
}

pub fn upper_merkle<H: Hash>(leaves: &[Output<H>]) -> Option<Vec<Vec<Output<H>>>> {
    if TypeId::of::<H>() != TypeId::of::<Blake2s>() {
        return None;
    }
    let backend = current()?;
    let leaves = leaves
        .iter()
        .map(|v| v.as_slice().try_into().unwrap())
        .collect::<Vec<Digest>>();
    Some(hashes::<H>(checked(backend.upper_tree(&leaves))))
}

fn program<T: Field + From<u64>>(
    expression: &Expression<T>,
    challenges: &[T],
    table_count: usize,
    ops: &mut Vec<Instruction>,
    constants: &mut Vec<F>,
) -> Result<(), String> {
    let constant = |value: T, ops: &mut Vec<Instruction>, constants: &mut Vec<F>| {
        ops.push(Instruction {
            code: 1,
            index: constants.len() as u32,
        });
        constants.push(fields(&[value]).unwrap()[0]);
    };
    match expression {
        Expression::Constant(c) => constant(*c, ops, constants),
        Expression::Challenge(i) => constant(challenges[*i], ops, constants),
        Expression::Polynomial(q) if q.rotation() == Rotation::cur() => ops.push(Instruction {
            code: 0,
            index: q.poly() as u32,
        }),
        Expression::CommonPolynomial(CommonPolynomial::EqXY(i)) => ops.push(Instruction {
            code: 0,
            index: (table_count + i) as u32,
        }),
        Expression::Negated(x) => {
            program(x, challenges, table_count, ops, constants)?;
            ops.push(Instruction { code: 4, index: 0 });
        }
        Expression::Sum(a, b) | Expression::Product(a, b) => {
            program(a, challenges, table_count, ops, constants)?;
            program(b, challenges, table_count, ops, constants)?;
            ops.push(Instruction {
                code: if matches!(expression, Expression::Sum(..)) {
                    2
                } else {
                    3
                },
                index: 0,
            });
        }
        Expression::Scaled(x, c) => {
            program(x, challenges, table_count, ops, constants)?;
            constant(*c, ops, constants);
            ops.push(Instruction { code: 3, index: 0 });
        }
        Expression::DistributePowers(xs, base) => {
            let mut reversed = xs.iter().rev();
            if let Some(last) = reversed.next() {
                program(last, challenges, table_count, ops, constants)?;
                for x in reversed {
                    program(base, challenges, table_count, ops, constants)?;
                    ops.push(Instruction { code: 3, index: 0 });
                    program(x, challenges, table_count, ops, constants)?;
                    ops.push(Instruction { code: 2, index: 0 });
                }
            }
        }
        _ => return Err("unsupported common polynomial or rotation in Quasar GPU sumcheck".into()),
    }
    Ok(())
}

fn begin_sumcheck<T: Field + From<u64>>(
    backend: &dyn ProverBackend,
    num_vars: usize,
    expression: &Expression<T>,
    polys: &[&MultilinearPolynomial<T>],
    challenges: &[T],
    ys: &[Vec<T>],
) -> Result<Box<dyn SumcheckSession>, Error> {
    let mut ops = Vec::new();
    let mut constants = Vec::new();
    program(expression, challenges, polys.len(), &mut ops, &mut constants)
        .map_err(Error::InvalidSumcheck)?;
    let tables = polys.iter().map(|p| fields(p.evals()).unwrap()).collect::<Vec<_>>();
    let eq_points = ys.iter().map(|p| fields(p).unwrap()).collect::<Vec<_>>();
    backend.sumcheck(&tables, &eq_points, num_vars, &ops, &constants)
        .map_err(Error::InvalidSumcheck)
}

/// Both sumcheck wire formats retain their native encoding. Only reductions
/// and table bindings execute on the device; Fiat–Shamir remains sequential.
pub fn sumcheck<T: Field + From<u64>, M: ClassicSumCheckRoundMessage<T>>(
    num_vars: usize,
    expression: &Expression<T>,
    polys: &[&MultilinearPolynomial<T>],
    challenges: &[T],
    ys: &[Vec<T>],
    mut claim: T,
    transcript: &mut impl FieldTranscriptWrite<T>,
) -> Option<Result<(Vec<T>, Vec<T>), Error>> {
    let backend = current()?;
    fields(&[claim])?;
    Some((|| {
        let mut session = begin_sumcheck(backend.as_ref(), num_vars, expression, polys, challenges, ys)?;
        let degree = expression.degree();
        let mut point = Vec::with_capacity(num_vars);
        let aux = M::auxiliary(degree);
        for _ in 0..num_vars {
            let evals: Vec<T> = owned(session.round(degree).map_err(Error::InvalidSumcheck)?);
            let message = M::from_gpu_evaluations(evals, claim)?;
            message.write(transcript)?;
            let r = transcript.squeeze_challenge();
            claim = message.evaluate(&aux, &r);
            point.push(r);
            session
                .bind(fields(&[r]).unwrap()[0])
                .map_err(Error::InvalidSumcheck)?;
        }
        let mut terminal: Vec<T> = owned(session.finish().map_err(Error::InvalidSumcheck)?);
        terminal.truncate(polys.len());
        Ok((point, terminal))
    })())
}

/// D3 writes the U and Q messages before drawing a challenge shared by both.
pub(crate) fn sumcheck_shared_pair<T: Field + From<u64>, M: ClassicSumCheckRoundMessage<T>>(
    num_vars: usize,
    polys: &[VirtualPolynomial<'_, T>; 2],
    mut claims: [T; 2],
    transcript: &mut impl FieldTranscriptWrite<T>,
) -> Option<Result<(Vec<T>, [T; 2]), Error>> {
    let backend = current()?;
    fields(&claims)?;
    Some((|| {
        let start = |p: &VirtualPolynomial<'_, T>| {
            begin_sumcheck(backend.as_ref(), num_vars, p.expression, &p.polys, p.challenges, p.ys)
        };
        let degree = polys[0].expression.degree();
        assert_eq!(degree, polys[1].expression.degree());
        let mut sessions = [start(&polys[0])?, start(&polys[1])?];
        let auxiliary = M::auxiliary(degree);
        let mut point = Vec::with_capacity(num_vars);
        for _ in 0..num_vars {
            let round = |s: &mut Box<dyn SumcheckSession>, claim| {
                let evals = s.round(degree).map_err(Error::InvalidSumcheck)?;
                M::from_gpu_evaluations(owned(evals), claim)
            };
            let messages = [round(&mut sessions[0], claims[0])?, round(&mut sessions[1], claims[1])?];
            for message in &messages {
                message.write(transcript)?;
            }
            let coin = transcript.squeeze_challenge();
            point.push(coin);
            claims = messages.map(|message| message.evaluate(&auxiliary, &coin));
            for session in &mut sessions {
                session.bind(fields(&[coin]).unwrap()[0]).map_err(Error::InvalidSumcheck)?;
            }
        }
        Ok((point, claims))
    })())
}

/// Stable C ABI supplied by qa_gpu_overlay; CPU-only builds do not link CUDA.
#[repr(C)]
pub struct RawVectorRequest {
    pub opcode: u32,
    pub n: usize,
    pub rows: usize,
    pub width: usize,
    pub a: *const F,
    pub b: *const F,
    pub aux: *const F,
    pub scalar: F,
}

#[derive(Clone, Copy)]
pub struct CudaApi {
    pub create: unsafe extern "C" fn() -> *mut c_void,
    pub destroy: unsafe extern "C" fn(*mut c_void),
    pub error: unsafe extern "C" fn() -> *const std::ffi::c_char,
    pub vector: unsafe extern "C" fn(*mut c_void, *const RawVectorRequest, *mut F) -> i32,
    pub tree:
        unsafe extern "C" fn(*mut c_void, *const *const F, usize, usize, usize, *mut u8) -> i32,
    pub upper: unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut u8) -> i32,
    pub sc_create: unsafe extern "C" fn(
        *mut c_void,
        *const *const F,
        usize,
        *const *const F,
        usize,
        usize,
        *const Instruction,
        usize,
        *const F,
        usize,
    ) -> *mut c_void,
    pub sc_round: unsafe extern "C" fn(*mut c_void, usize, *mut F) -> i32,
    pub sc_bind: unsafe extern "C" fn(*mut c_void, F) -> i32,
    pub sc_finish: unsafe extern "C" fn(*mut c_void, *mut F) -> i32,
    pub sc_destroy: unsafe extern "C" fn(*mut c_void),
}

struct Context {
    raw: *mut c_void,
    api: CudaApi,
}
unsafe impl Send for Context {}
impl Drop for Context {
    fn drop(&mut self) {
        unsafe { (self.api.destroy)(self.raw) };
    }
}

pub struct CudaBackend {
    context: Arc<Mutex<Context>>,
    api: CudaApi,
    stats: Arc<Mutex<BTreeMap<String, KernelStats>>>,
}

impl CudaBackend {
    /// # Safety
    /// Every callback must implement the documented ABI and remain valid for
    /// this backend's lifetime, including any outstanding sumcheck sessions.
    pub unsafe fn new(api: CudaApi) -> Result<Arc<Self>, String> {
        let raw = (api.create)();
        if raw.is_null() {
            return Err(CStr::from_ptr((api.error)()).to_string_lossy().into_owned());
        }
        Ok(Arc::new(Self {
            context: Arc::new(Mutex::new(Context { raw, api })),
            api,
            stats: Arc::new(Mutex::new(BTreeMap::new())),
        }))
    }
    fn status(&self, status: i32) -> Result<(), String> {
        if status == 0 {
            Ok(())
        } else {
            Err(unsafe { CStr::from_ptr((self.api.error)()) }
                .to_string_lossy()
                .into_owned())
        }
    }
    fn record(&self, name: &str, start: Instant) {
        let mut stats = self.stats.lock().unwrap();
        let entry = stats.entry(name.into()).or_default();
        entry.calls += 1;
        entry.wall_ms += start.elapsed().as_secs_f64() * 1000.;
    }
    fn decode_tree(mut raw: Vec<Digest>, mut n: usize) -> DigestTree {
        let mut tree = Vec::new();
        let mut offset = 0;
        while n > 0 {
            tree.push(raw[offset..offset + n].to_vec());
            offset += n;
            n >>= 1;
        }
        raw.clear();
        tree
    }
}

impl ProverBackend for CudaBackend {
    fn vector(&self, op: VectorOp<'_>) -> Result<Vec<F>, String> {
        let valid = match &op {
            VectorOp::Wht(v) | VectorOp::Interpolate(v) | VectorOp::BitReverse(v) => v.len().is_power_of_two(),
            VectorOp::Tensor { point, .. } => point.len() < (usize::BITS as usize),
            VectorOp::Mle { values, point } => {
                point.len() < (usize::BITS as usize) && values.len() == 1usize << point.len()
            }
            VectorOp::Rows { values, rows, a, b } => {
                *rows > 0
                    && values.len() % rows == 0
                    && (values.len() / rows).is_power_of_two()
                    && a.len() == *rows
                    && b.len() == *rows
            }
            VectorOp::Endpoint {
                message,
                coefficients,
                rate,
            } => {
                message.len().is_power_of_two()
                    && *rate >= 2
                    && rate.is_power_of_two()
                    && message.len().checked_mul(rate - 1) == Some(coefficients.len())
            }
            VectorOp::Encode {
                coefficients,
                table,
                log_rate,
            } => {
                coefficients.len().is_power_of_two()
                    && *log_rate < (usize::BITS as usize)
                    && coefficients.len().checked_shl(*log_rate as u32).is_some()
                    && table.len() >= *log_rate + coefficients.len().ilog2() as usize
                    && table
                        .iter()
                        .skip(*log_rate)
                        .take(coefficients.len().ilog2() as usize)
                        .enumerate()
                        .all(|(i, v)| v.len() == 1usize << (i + log_rate))
            }
            VectorOp::Fold {
                values, weights, ..
            } => {
                values.len() >= 2
                    && values.len().is_power_of_two()
                    && weights.len() == values.len() / 2
            }
            VectorOp::NativeSumcheck {
                eq,
                values,
                challenge,
            } => {
                eq.len() == values.len()
                    && values.len().is_power_of_two()
                    && (challenge.is_none() || values.len() >= 2)
            }
            VectorOp::LinearCombination { values, scalars } => {
                !values.is_empty()
                    && values.len() == scalars.len()
                    && values[0].len().is_power_of_two()
                    && values.iter().all(|v| v.len() == values[0].len())
            }
        };
        if !valid {
            return Err("invalid dimensions for Quasar GPU vector operation".into());
        }
        let start = Instant::now();
        let mut sources = Vec::<*const F>::new();
        let mut auxiliary = Vec::<F>::new();
        let mut request = RawVectorRequest {
            opcode: 0,
            n: 0,
            rows: 0,
            width: 0,
            a: std::ptr::null(),
            b: std::ptr::null(),
            aux: std::ptr::null(),
            scalar: F::ZERO,
        };
        let (name, len) = match op {
            VectorOp::Wht(v) => {
                request.n = v.len();
                request.a = v.as_ptr();
                ("wht", v.len())
            }
            VectorOp::BitReverse(values) => {
                request.opcode = 10;
                request.n = values.len();
                request.a = values.as_ptr();
                ("bit_reverse", values.len())
            }
            VectorOp::Tensor { point, hadamard } => {
                request.opcode = 1;
                request.n = point.len();
                request.width = usize::from(hadamard);
                request.a = point.as_ptr();
                ("tensor", 1usize << point.len())
            }
            VectorOp::Mle { values, point } => {
                request.opcode = 2;
                request.n = values.len();
                request.width = point.len();
                request.a = values.as_ptr();
                request.b = point.as_ptr();
                ("mle", 1)
            }
            VectorOp::Rows { values, rows, a, b } => {
                request.opcode = 3;
                request.n = values.len() / rows;
                request.rows = rows;
                request.a = values.as_ptr();
                request.b = a.as_ptr();
                request.aux = b.as_ptr();
                ("row_combine", 2 * request.n)
            }
            VectorOp::Endpoint {
                message,
                coefficients,
                rate,
            } => {
                request.opcode = 4;
                request.n = message.len();
                request.width = rate;
                request.a = message.as_ptr();
                request.b = coefficients.as_ptr();
                ("qa_endpoint", message.len() * (rate + 1))
            }
            VectorOp::Interpolate(values) => {
                request.opcode = 5;
                request.n = values.len();
                request.a = values.as_ptr();
                ("basefold_interpolate", 2 * values.len())
            }
            VectorOp::Encode {
                coefficients,
                table,
                log_rate,
            } => {
                request.opcode = 6;
                request.n = coefficients.len();
                request.width = log_rate;
                request.a = coefficients.as_ptr();
                for level in table
                    .iter()
                    .skip(log_rate)
                    .take(coefficients.len().ilog2() as usize)
                {
                    sources.push(level.as_ptr());
                }
                request.b = sources.as_ptr().cast();
                ("basefold_encode", coefficients.len() << log_rate)
            }
            VectorOp::Fold {
                values,
                weights,
                challenge,
            } => {
                request.opcode = 7;
                request.n = values.len();
                request.a = values.as_ptr();
                request.scalar = challenge;
                for &(x, w) in weights {
                    auxiliary.extend([x, w]);
                }
                request.b = auxiliary.as_ptr();
                ("basefold_fold", values.len() / 2)
            }
            VectorOp::NativeSumcheck {
                eq,
                values,
                challenge,
            } => {
                request.opcode = 8;
                request.n = values.len();
                request.a = eq.as_ptr();
                request.b = values.as_ptr();
                request.width = usize::from(challenge.is_some());
                request.scalar = challenge.unwrap_or(F::ZERO);
                ("basefold_sumcheck", 2 * (values.len() >> request.width) + 3)
            }
            VectorOp::LinearCombination { values, scalars } => {
                request.opcode = 9;
                request.n = values[0].len();
                request.rows = values.len();
                for value in values {
                    sources.push(value.as_ptr());
                }
                request.a = sources.as_ptr().cast();
                request.b = scalars.as_ptr();
                ("linear_combination", request.n)
            }
        };
        let mut output = vec![F::ZERO; len];
        let context = self.context.lock().unwrap();
        self.status(unsafe { (self.api.vector)(context.raw, &request, output.as_mut_ptr()) })?;
        drop(context);
        self.record(name, start);
        Ok(output)
    }
    fn tree(&self, rows: &[&[F]], leaf_width: usize) -> Result<DigestTree, String> {
        let start = Instant::now();
        let n = rows.first().ok_or("empty GPU Merkle matrix")?.len();
        if !n.is_power_of_two()
            || rows.iter().any(|r| r.len() != n)
            || !leaf_width.is_power_of_two()
            || n < leaf_width
        {
            return Err("invalid GPU Merkle dimensions".into());
        }
        let values = rows.iter().map(|r| r.as_ptr()).collect::<Vec<_>>();
        let count = n / leaf_width;
        let mut output = vec![[0u8; 32]; 2 * count - 1];
        let context = self.context.lock().unwrap();
        self.status(unsafe {
            (self.api.tree)(
                context.raw,
                values.as_ptr(),
                rows.len(),
                n,
                leaf_width,
                output.as_mut_ptr().cast(),
            )
        })?;
        drop(context);
        self.record("merkle_tree", start);
        Ok(Self::decode_tree(output, count))
    }
    fn upper_tree(&self, leaves: &[Digest]) -> Result<DigestTree, String> {
        if !leaves.len().is_power_of_two() {
            return Err("invalid GPU leaf count".into());
        }
        let start = Instant::now();
        let mut output = vec![[0u8; 32]; 2 * leaves.len() - 1];
        let context = self.context.lock().unwrap();
        self.status(unsafe {
            (self.api.upper)(
                context.raw,
                leaves.as_ptr().cast(),
                leaves.len(),
                output.as_mut_ptr().cast(),
            )
        })?;
        drop(context);
        self.record("merkle_upper", start);
        Ok(Self::decode_tree(output, leaves.len()))
    }
    fn sumcheck(
        &self,
        tables: &[&[F]],
        eq_points: &[&[F]],
        num_vars: usize,
        instructions: &[Instruction],
        constants: &[F],
    ) -> Result<Box<dyn SumcheckSession>, String> {
        let n = 1usize
            .checked_shl(num_vars as u32)
            .ok_or("GPU sumcheck dimension overflow")?;
        if tables.iter().any(|t| t.len() != n) || eq_points.iter().any(|p| p.len() != num_vars) {
            return Err("GPU sumcheck table dimensions differ".into());
        }
        let tables = tables.iter().map(|t| t.as_ptr()).collect::<Vec<_>>();
        let points = eq_points.iter().map(|p| p.as_ptr()).collect::<Vec<_>>();
        let start = Instant::now();
        let context = self.context.lock().unwrap();
        let raw = unsafe {
            (self.api.sc_create)(
                context.raw,
                tables.as_ptr(),
                tables.len(),
                points.as_ptr(),
                points.len(),
                num_vars,
                instructions.as_ptr(),
                instructions.len(),
                constants.as_ptr(),
                constants.len(),
            )
        };
        drop(context);
        if raw.is_null() {
            return Err(unsafe { CStr::from_ptr((self.api.error)()) }
                .to_string_lossy()
                .into_owned());
        }
        self.record("sumcheck_session", start);
        Ok(Box::new(CudaSumcheck {
            raw,
            api: self.api,
            count: tables.len() + points.len(),
            stats: self.stats.clone(),
            context: self.context.clone(),
        }))
    }
    fn stats(&self) -> BTreeMap<String, KernelStats> {
        self.stats.lock().unwrap().clone()
    }
}

struct CudaSumcheck {
    raw: *mut c_void,
    api: CudaApi,
    count: usize,
    stats: Arc<Mutex<BTreeMap<String, KernelStats>>>,
    context: Arc<Mutex<Context>>,
}
unsafe impl Send for CudaSumcheck {}
impl CudaSumcheck {
    fn status(&self, status: i32) -> Result<(), String> {
        if status == 0 {
            Ok(())
        } else {
            Err(unsafe { CStr::from_ptr((self.api.error)()) }
                .to_string_lossy()
                .into_owned())
        }
    }
    fn record(&self, name: &str, start: Instant) {
        let mut stats = self.stats.lock().unwrap();
        let value = stats.entry(name.into()).or_default();
        value.calls += 1;
        value.wall_ms += start.elapsed().as_secs_f64() * 1000.;
    }
}
impl SumcheckSession for CudaSumcheck {
    fn round(&mut self, degree: usize) -> Result<Vec<F>, String> {
        let start = Instant::now();
        let mut out = vec![F::ZERO; degree + 1];
        self.status(unsafe { (self.api.sc_round)(self.raw, degree, out.as_mut_ptr()) })?;
        self.record("sumcheck_round", start);
        Ok(out)
    }
    fn bind(&mut self, r: F) -> Result<(), String> {
        let start = Instant::now();
        let result = self.status(unsafe { (self.api.sc_bind)(self.raw, r) });
        self.record("sumcheck_bind", start);
        result
    }
    fn finish(&mut self) -> Result<Vec<F>, String> {
        let start = Instant::now();
        let mut out = vec![F::ZERO; self.count];
        self.status(unsafe { (self.api.sc_finish)(self.raw, out.as_mut_ptr()) })?;
        self.record("sumcheck_finish", start);
        Ok(out)
    }
}
impl Drop for CudaSumcheck {
    fn drop(&mut self) {
        let _guard = self.context.lock().unwrap();
        unsafe { (self.api.sc_destroy)(self.raw) }
    }
}
