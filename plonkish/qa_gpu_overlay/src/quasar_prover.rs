//! Full Quasar GPU prover, retaining the existing device-resident QA encoder.
use crate::{
    gpu::{GpuQaDeviceOutput, GpuQaTiming},
    quasar_commit::CudaQuasarCommitter,
};
use plonkish_backend::{
    pcs::multilinear::{
        quasar::{
            self, CommitmentChunk, QABaseCommitment, QABaseFullOpenTwoLayerGkrProverOutput,
            QABaseOpenTimings, QABaseProverParams, QACodewordRows,
        },
        quasar_gpu::{self, CudaApi, CudaBackend, Instruction, ProverBackend, RawVectorRequest},
    },
    util::{hash::Blake2s, new_fields::Mersenne127 as F, transcript::{TranscriptWrite, UniformIndexTranscript}},
    Error,
};
use std::{
    ffi::{c_char, c_void},
    sync::Arc,
};

extern "C" {
    fn quasar_gpu_create() -> *mut c_void;
    fn quasar_gpu_destroy(raw: *mut c_void);
    fn qa_gpu_last_error_m127_mont() -> *const c_char;
    fn quasar_gpu_vector(raw: *mut c_void, request: *const RawVectorRequest, output: *mut F)
        -> i32;
    fn quasar_gpu_tree(
        raw: *mut c_void,
        values: *const *const F,
        rows: usize,
        columns: usize,
        width: usize,
        output: *mut u8,
    ) -> i32;
    fn quasar_gpu_upper(raw: *mut c_void, leaves: *const u8, count: usize, output: *mut u8) -> i32;
    fn quasar_gpu_sc_create(
        context: *mut c_void,
        tables: *const *const F,
        count: usize,
        points: *const *const F,
        point_count: usize,
        num_vars: usize,
        ops: *const Instruction,
        op_count: usize,
        constants: *const F,
        constant_count: usize,
    ) -> *mut c_void;
    fn quasar_gpu_sc_round(raw: *mut c_void, degree: usize, output: *mut F) -> i32;
    fn quasar_gpu_sc_bind(raw: *mut c_void, challenge: F) -> i32;
    fn quasar_gpu_sc_finish(raw: *mut c_void, output: *mut F) -> i32;
    fn quasar_gpu_sc_destroy(raw: *mut c_void);
}

pub fn cuda_backend() -> Result<Arc<CudaBackend>, String> {
    // These callbacks are statically linked from cuda/qa_mersenne127.cu.
    unsafe {
        CudaBackend::new(CudaApi {
            create: quasar_gpu_create,
            destroy: quasar_gpu_destroy,
            error: qa_gpu_last_error_m127_mont,
            vector: quasar_gpu_vector,
            tree: quasar_gpu_tree,
            upper: quasar_gpu_upper,
            sc_create: quasar_gpu_sc_create,
            sc_round: quasar_gpu_sc_round,
            sc_bind: quasar_gpu_sc_bind,
            sc_finish: quasar_gpu_sc_finish,
            sc_destroy: quasar_gpu_sc_destroy,
        })
    }
}

pub type GpuCommitment = QABaseCommitment<F, Blake2s, GpuQaDeviceOutput>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpeningAcceleration {
    Full,
    ResidentRows,
    Endpoint,
}

pub struct QuasarGpuProver {
    pub committer: CudaQuasarCommitter,
    pub backend: Arc<CudaBackend>,
    last_commit_timing: GpuQaTiming,
    opening_acceleration: OpeningAcceleration,
}

struct ResidentRows<'a> {
    input: &'a crate::gpu::GpuQaInput,
    output: &'a GpuQaDeviceOutput,
}
impl QACodewordRows<F> for ResidentRows<'_> {
    fn num_rows(&self) -> usize {
        self.input.num_rows()
    }
    fn num_cols(&self) -> usize {
        self.input.num_cols()
    }
    fn row(&self, index: usize) -> &[F] {
        self.input.row(index)
    }
    fn accelerated_row_combine(
        &self,
        a: &[F],
        b: &[F],
    ) -> Option<Result<(Vec<F>, Vec<F>), String>> {
        Some(self.output.combine_message_rows(self.num_cols(), a, b))
    }
}

impl QuasarGpuProver {
    pub fn new(
        pp: &QABaseProverParams<F, Blake2s>,
        word: &[Vec<F>],
        batch_rows: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            backend: cuda_backend()?,
            committer: CudaQuasarCommitter::new(pp, word, batch_rows)?,
            last_commit_timing: GpuQaTiming::default(),
            opening_acceleration: OpeningAcceleration::Full,
        })
    }
    pub fn set_opening_acceleration(&mut self, acceleration: OpeningAcceleration) {
        self.opening_acceleration = acceleration;
    }
    pub fn commit(
        &mut self,
        pp: &QABaseProverParams<F, Blake2s>,
        transcript: &mut impl TranscriptWrite<CommitmentChunk<Blake2s>, F>,
    ) -> Result<GpuCommitment, Error> {
        let backend: Arc<dyn ProverBackend> = self.backend.clone();
        let (comm, timing) = quasar_gpu::with_backend(backend, || {
            self.committer.commit_full_gpu_and_write(pp, transcript)
        })?
        .map_err(Error::InvalidPcsOpen)?;
        self.last_commit_timing = timing;
        Ok(comm)
    }
    pub fn last_commit_timing(&self) -> &GpuQaTiming {
        &self.last_commit_timing
    }
    pub fn open_d3(
        &self,
        pp: &QABaseProverParams<F, Blake2s>,
        index: &quasar::d3::IndexProver<Blake2s>,
        comm: &GpuCommitment,
        left: &[F],
        right: &[F],
        value: F,
        transcript: &mut (impl TranscriptWrite<CommitmentChunk<Blake2s>, F> + UniformIndexTranscript),
    ) -> Result<(), Error> {
        let rows = ResidentRows { input: self.committer.word(), output: &comm.codeword };
        quasar_gpu::with_backend(self.backend.clone(), || {
            quasar::d3::prove(pp, index, &rows, comm, left, right, value, transcript)
        })?
    }
    pub fn open(
        &self,
        pp: &QABaseProverParams<F, Blake2s>,
        comm: &GpuCommitment,
        z_left: Vec<F>,
        z_right: Vec<F>,
        value: F,
        merged: bool,
        transcript: &mut impl TranscriptWrite<CommitmentChunk<Blake2s>, F>,
    ) -> Result<QABaseFullOpenTwoLayerGkrProverOutput, Error> {
        self.open_profiled(pp, comm, z_left, z_right, value, merged, transcript)
            .map(|(proof, _)| proof)
    }

    pub fn open_profiled(
        &self,
        pp: &QABaseProverParams<F, Blake2s>,
        comm: &GpuCommitment,
        z_left: Vec<F>,
        z_right: Vec<F>,
        value: F,
        merged: bool,
        transcript: &mut impl TranscriptWrite<CommitmentChunk<Blake2s>, F>,
    ) -> Result<
        (
            QABaseFullOpenTwoLayerGkrProverOutput,
            Option<QABaseOpenTimings>,
        ),
        Error,
    > {
        let backend: Arc<dyn ProverBackend> = self.backend.clone();
        let rows = ResidentRows {
            input: self.committer.word(),
            output: &comm.codeword,
        };
        if self.opening_acceleration == OpeningAcceleration::Endpoint && merged {
            return quasar::prove_qabase_open_dp23_profiled_with_endpoint_backend(
                pp, &rows, comm, z_left, z_right, value, transcript, Some(backend),
            ).map(|(proof, timings)| (proof, Some(timings)));
        }
        let prove = || {
            if merged {
                quasar::prove_qabase_open_dp23_merged_profiled(
                    pp, &rows, comm, z_left, z_right, value, transcript,
                )
                .map(|(proof, timings)| (proof, Some(timings)))
            } else {
                quasar::prove_qabase_open_full_two_layer_gkr(
                    pp, &rows, comm, z_left, z_right, value, transcript,
                )
                .map(|proof| (proof, None))
            }
        };
        if self.opening_acceleration == OpeningAcceleration::ResidentRows {
            prove()
        } else {
            quasar_gpu::with_backend(backend, prove)?
        }
    }
}
