// Included after qa_mersenne127.cu: reuse its exact Montgomery arithmetic,
// fused shared-memory WHT, and backend-compatible BLAKE2b-256 compression.
#include <array>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
#define QGPU(call)                                                             \
  do {                                                                         \
    cudaError_t e_ = (call);                                                   \
    if (e_ != cudaSuccess)                                                     \
      throw std::runtime_error(std::string(#call) + ": " +                     \
                               cudaGetErrorString(e_));                        \
  } while (false)
constexpr M127Mont QONE{2, 0};

struct QInstruction {
  uint32_t code, index;
};
struct QVectorRequest {
  uint32_t opcode;
  size_t n, rows, width;
  const M127Mont *a, *b, *aux;
  M127Mont scalar;
};

struct QArena {
  cudaStream_t stream = nullptr;
  std::array<void *, 12> slots{};
  std::array<size_t, 12> capacities{};
  std::vector<void *> host_slots;
  std::vector<size_t> host_capacities;
  std::vector<QArena *> session_pool;
  QArena() { QGPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
  ~QArena() {
    if (stream)
      cudaStreamSynchronize(stream);
    for (auto p : session_pool)
      delete p;
    for (auto p : slots)
      if (p)
        cudaFree(p);
    for (auto p : host_slots)
      if (p)
        cudaFreeHost(p);
    if (stream)
      cudaStreamDestroy(stream);
  }
  void *host_buffer(size_t slot, size_t bytes) {
    if (slot >= host_slots.size()) {
      host_slots.resize(slot + 1, nullptr);
      host_capacities.resize(slot + 1, 0);
    }
    bytes = std::max(size_t(1), bytes);
    if (host_capacities[slot] < bytes) {
      if (host_slots[slot]) {
        QGPU(cudaFreeHost(host_slots[slot]));
        host_slots[slot] = nullptr;
        host_capacities[slot] = 0;
      }
      QGPU(cudaMallocHost(&host_slots[slot], bytes));
      host_capacities[slot] = bytes;
    }
    return host_slots[slot];
  }
  template <class T>
  void copy_to(T *device, const T *host, size_t n, size_t slot) {
    if (!n)
      return;
    void *pinned = host_buffer(slot, n * sizeof(T));
    std::memcpy(pinned, host, n * sizeof(T));
    QGPU(cudaMemcpyAsync(device, pinned, n * sizeof(T), cudaMemcpyHostToDevice,
                         stream));
  }
  M127Mont *upload_rows(size_t slot, const M127Mont *const *rows, size_t count,
                        size_t n) {
    auto out = reserve<M127Mont>(slot, count * n);
    auto host = static_cast<M127Mont *>(
        host_buffer(slot, count * n * sizeof(M127Mont)));
    for (size_t i = 0; i < count; ++i)
      std::memcpy(host + i * n, rows[i], n * sizeof(M127Mont));
    QGPU(cudaMemcpyAsync(out, host, count * n * sizeof(M127Mont),
                         cudaMemcpyHostToDevice, stream));
    return out;
  }
  template <class T> T *reserve(size_t slot, size_t n) {
    if (n > SIZE_MAX / sizeof(T))
      throw std::runtime_error("GPU allocation size overflow");
    size_t bytes = std::max(size_t(1), n * sizeof(T));
    if (capacities[slot] < bytes) {
      if (slots[slot]) {
        QGPU(cudaFree(slots[slot]));
        slots[slot] = nullptr;
        capacities[slot] = 0;
      }
      QGPU(cudaMalloc(&slots[slot], bytes));
      capacities[slot] = bytes;
    }
    return static_cast<T *>(slots[slot]);
  }
  template <class T> T *upload(size_t slot, const T *host, size_t n) {
    T *p = reserve<T>(slot, n);
    copy_to(p, host, n, slot);
    return p;
  }
  template <class T> void download(T *host, const T *device, size_t n) {
    void *pinned = host_buffer(12, n * sizeof(T));
    if (n)
      QGPU(cudaMemcpyAsync(pinned, device, n * sizeof(T),
                           cudaMemcpyDeviceToHost, stream));
    QGPU(cudaStreamSynchronize(stream));
    if (n)
      std::memcpy(host, pinned, n * sizeof(T));
  }
};

unsigned qblocks(size_t n) {
  return unsigned(std::min(size_t(4096), (n + THREADS - 1) / THREADS));
}
void qwht(M127Mont *data, size_t n, size_t vectors, cudaStream_t stream) {
  if (n <= TILE)
    wht_initial_small<<<vectors, THREADS, n * sizeof(M127Mont), stream>>>(
        data, n, vectors);
  else {
    wht_initial<<<vectors *(n / TILE), THREADS, TILE * sizeof(M127Mont),
                  stream>>>(data, n, vectors);
    for (size_t step = TILE; step < n; step <<= 1)
      wht_layer<<<(vectors * n / 2 + THREADS - 1) / THREADS, THREADS, 0,
                  stream>>>(data, n, vectors, step);
  }
  QGPU(cudaGetLastError());
}

__global__ void qtensor(M127Mont *data, size_t n, M127Mont r, bool hadamard) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x) {
    M127Mont x = data[i];
    if (hadamard) {
      data[n + i] = montgomery_mul(x, sub_mod(QONE, add_mod(r, r)));
    } else {
      data[n + i] = montgomery_mul(x, r);
      data[i] = sub_mod(x, data[n + i]);
    }
  }
}
__global__ void qinit_one(M127Mont *output) { output[0] = QONE; }
void qtensor_build(M127Mont *out, const M127Mont *point, size_t vars,
                   bool hadamard, cudaStream_t stream) {
  qinit_one<<<1, 1, 0, stream>>>(out);
  for (size_t bit = 0; bit < vars; ++bit)
    qtensor<<<qblocks(size_t(1) << bit), THREADS, 0, stream>>>(
        out, size_t(1) << bit, point[bit], hadamard);
  QGPU(cudaGetLastError());
}

__global__ void qbind(const M127Mont *input, M127Mont *output, size_t n,
                      M127Mont r, bool coefficients) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x) {
    M127Mont a = input[2 * i], b = input[2 * i + 1];
    output[i] = add_mod(a, montgomery_mul(r, coefficients ? b : sub_mod(b, a)));
  }
}
__global__ void qrows(const M127Mont *values, const M127Mont *a,
                      const M127Mont *b, M127Mont *out, size_t n, size_t rows,
                      bool pair) {
  for (size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x; j < n;
       j += size_t(gridDim.x) * blockDim.x) {
    M127Mont x{0, 0}, y{0, 0};
    for (size_t row = 0; row < rows; ++row) {
      M127Mont v = values[row * n + j];
      x = add_mod(x, montgomery_mul(a[row], v));
      if (pair)
        y = add_mod(y, montgomery_mul(b[row], v));
    }
    out[j] = x;
    if (pair)
      out[n + j] = y;
  }
}
__global__ void qinterpolate(M127Mont *data, size_t n, size_t half) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n / 2;
       i += size_t(gridDim.x) * blockDim.x) {
    size_t left = (i / half) * (2 * half) + (i % half);
    data[left + half] = sub_mod(data[left + half], data[left]);
  }
}
__global__ void qreverse(const M127Mont *input, M127Mont *output, size_t n,
                         unsigned bits) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x) {
    size_t j = bits ? (__brevll(uint64_t(i)) >> (64 - bits)) : 0;
    output[j] = input[i];
  }
}
__global__ void qrepeat(const M127Mont *input, M127Mont *output, size_t n,
                        size_t rate) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n * rate;
       i += size_t(gridDim.x) * blockDim.x)
    output[i] = input[i / rate];
}
__global__ void qencode_layer(M127Mont *data, const M127Mont *level, size_t n,
                              size_t half) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n / 2;
       i += size_t(gridDim.x) * blockDim.x) {
    size_t j = i % half, left = (i / half) * (2 * half) + j;
    M127Mont a = data[left], b = montgomery_mul(data[left + half], level[j]);
    data[left] = add_mod(a, b);
    data[left + half] = sub_mod(a, b);
  }
}
__global__ void qfold(const M127Mont *input, const M127Mont *weights,
                      M127Mont *out, size_t n, M127Mont r) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x) {
    M127Mont a = input[2 * i], b = input[2 * i + 1], x = weights[2 * i],
             w = weights[2 * i + 1];
    out[i] = add_mod(
        a, montgomery_mul(montgomery_mul(sub_mod(r, x), sub_mod(b, a)), w));
  }
}

__global__ void qreduce(const M127Mont *input, M127Mont *output, size_t n,
                        size_t rows) {
  __shared__ M127Mont shared[THREADS];
  size_t row = blockIdx.y;
  M127Mont sum{0, 0};
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x)
    sum = add_mod(sum, input[row * n + i]);
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned stride = THREADS / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride)
      shared[threadIdx.x] =
          add_mod(shared[threadIdx.x], shared[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0)
    output[row * gridDim.x + blockIdx.x] = shared[0];
}
M127Mont *qreduce_all(QArena &arena, M127Mont *input, size_t n, size_t rows,
                      size_t slot_a = 8, size_t slot_b = 9) {
  bool toggle = false;
  while (n > 1) {
    size_t count = std::min(size_t(1024), (n + THREADS - 1) / THREADS);
    auto out = arena.reserve<M127Mont>(toggle ? slot_b : slot_a, count * rows);
    qreduce<<<dim3(unsigned(count), unsigned(rows)), THREADS, 0,
              arena.stream>>>(input, out, n, rows);
    input = out;
    n = count;
    toggle = !toggle;
  }
  QGPU(cudaGetLastError());
  return input;
}
__global__ void qpi(const M127Mont *eq, const M127Mont *values,
                    M127Mont *partials, size_t n) {
  __shared__ M127Mont shared[3][THREADS];
  M127Mont c[3] = {{0, 0}, {0, 0}, {0, 0}};
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n / 2;
       i += size_t(gridDim.x) * blockDim.x) {
    M127Mont a = values[2 * i], b = values[2 * i + 1], x = eq[2 * i],
             y = eq[2 * i + 1];
    c[0] = add_mod(c[0], montgomery_mul(a, x));
    c[1] = add_mod(c[1], add_mod(montgomery_mul(b, x), montgomery_mul(a, y)));
    c[2] = add_mod(c[2], montgomery_mul(b, y));
  }
  for (unsigned k = 0; k < 3; ++k)
    shared[k][threadIdx.x] = c[k];
  __syncthreads();
  for (unsigned stride = THREADS / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride)
      for (unsigned k = 0; k < 3; ++k)
        shared[k][threadIdx.x] =
            add_mod(shared[k][threadIdx.x], shared[k][threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0)
    for (unsigned k = 0; k < 3; ++k)
      partials[k * gridDim.x + blockIdx.x] = shared[k][0];
}

__device__ void qhash_init(uint64_t *h) {
  const uint64_t iv[8] = {0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
                          0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
                          0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
                          0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
  for (unsigned i = 0; i < 8; ++i)
    h[i] = iv[i];
  h[0] ^= 0x01010020ULL;
}
__global__ void qhash_fields(const M127Mont *values, uint8_t *digests,
                             size_t rows, size_t columns, size_t width) {
  for (size_t leaf = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       leaf < columns / width; leaf += size_t(gridDim.x) * blockDim.x) {
    uint64_t h[8];
    qhash_init(h);
    size_t fields = rows * width, bytes = fields * 16;
    for (size_t start = 0; start < fields; start += 8) {
      uint64_t m[16] = {};
      for (size_t lane = 0; lane < 8 && start + lane < fields; ++lane) {
        size_t i = start + lane;
        M127Mont v = divide_by_two_mod_p(
            values[(i / width) * columns + leaf * width + i % width]);
        m[2 * lane] = v.lo;
        m[2 * lane + 1] = v.hi;
      }
      size_t processed = (start + 8) * 16 < bytes ? (start + 8) * 16 : bytes;
      blake2b_compress(h, m, processed, processed == bytes);
    }
    uint64_t *out = reinterpret_cast<uint64_t *>(digests + leaf * 32);
    for (unsigned i = 0; i < 4; ++i)
      out[i] = h[i];
  }
}
__global__ void qhash_parents(const uint8_t *input, uint8_t *output,
                              size_t parents) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < parents;
       i += size_t(gridDim.x) * blockDim.x) {
    uint64_t h[8], m[16] = {};
    qhash_init(h);
    const uint64_t *words = reinterpret_cast<const uint64_t *>(input + 64 * i);
    for (unsigned j = 0; j < 8; ++j)
      m[j] = words[j];
    blake2b_compress(h, m, 64, true);
    uint64_t *out = reinterpret_cast<uint64_t *>(output + 32 * i);
    for (unsigned j = 0; j < 4; ++j)
      out[j] = h[j];
  }
}
void qtree_layers(uint8_t *tree, size_t n, cudaStream_t stream) {
  size_t offset = 0, next = n;
  while (n > 1) {
    qhash_parents<<<qblocks(n / 2), THREADS, 0, stream>>>(
        tree + offset * 32, tree + next * 32, n / 2);
    offset = next;
    n >>= 1;
    next += n;
  }
  QGPU(cudaGetLastError());
}

template <class Function> int qguard(Function function) {
  try {
    function();
    return 0;
  } catch (const std::exception &e) {
    set_error_text(e.what());
    return 1;
  }
}

void qvector(QArena &arena, const QVectorRequest &r, M127Mont *output) {
  auto stream = arena.stream;
  if (r.opcode == 0) {
    auto data = arena.upload(0, r.a, r.n);
    qwht(data, r.n, 1, stream);
    arena.download(output, data, r.n);
  } else if (r.opcode == 1) {
    auto data = arena.reserve<M127Mont>(0, size_t(1) << r.n);
    qtensor_build(data, r.a, r.n, r.width != 0, stream);
    arena.download(output, data, size_t(1) << r.n);
  } else if (r.opcode == 2) {
    auto data = arena.upload(0, r.a, r.n);
    auto other = arena.reserve<M127Mont>(1, r.n);
    size_t n = r.n;
    for (size_t bit = 0; bit < r.width; ++bit) {
      qbind<<<qblocks(n / 2), THREADS, 0, stream>>>(data, other, n / 2,
                                                    r.b[bit], false);
      std::swap(data, other);
      n >>= 1;
    }
    arena.download(output, data, 1);
  } else if (r.opcode == 3 || r.opcode == 9) {
    auto values = r.opcode == 3
                      ? arena.upload(0, r.a, r.n * r.rows)
                      : arena.upload_rows(
                            0, reinterpret_cast<const M127Mont *const *>(r.a),
                            r.rows, r.n);
    auto a = arena.upload(1, r.b, r.rows);
    auto b = r.opcode == 3 ? arena.upload(2, r.aux, r.rows) : nullptr;
    auto out = arena.reserve<M127Mont>(3, r.n * (r.opcode == 3 ? 2 : 1));
    qrows<<<qblocks(r.n), THREADS, 0, stream>>>(values, a, b, out, r.n, r.rows,
                                                r.opcode == 3);
    arena.download(output, out, r.n * (r.opcode == 3 ? 2 : 1));
  } else if (r.opcode == 4) {
    auto input = arena.upload(0, r.a, r.n);
    auto coefficients = arena.upload(1, r.b, r.n * (r.width - 1));
    auto middle = arena.reserve<M127Mont>(2, r.n);
    auto parity = arena.reserve<M127Mont>(3, r.n * (r.width - 1));
    auto out = arena.reserve<M127Mont>(4, r.n * (r.width + 1));
    QGPU(cudaMemcpyAsync(middle, input, r.n * sizeof(M127Mont),
                         cudaMemcpyDeviceToDevice, stream));
    qwht(middle, r.n, 1, stream);
    scale_blocks<<<(r.n * (r.width - 1) + THREADS - 1) / THREADS, THREADS, 0,
                   stream>>>(middle, coefficients, parity, r.n, 1, r.width - 1);
    qwht(parity, r.n, r.width - 1, stream);
    assemble_codeword<<<(r.n * r.width + THREADS - 1) / THREADS, THREADS, 0,
                        stream>>>(input, parity, out, r.n, 1, r.width);
    QGPU(cudaMemcpyAsync(out + r.n * r.width, middle, r.n * sizeof(M127Mont),
                         cudaMemcpyDeviceToDevice, stream));
    arena.download(output, out, r.n * (r.width + 1));
  } else if (r.opcode == 5) {
    auto data = arena.upload(0, r.a, r.n);
    auto out = arena.reserve<M127Mont>(1, r.n * 2);
    unsigned bits = 0;
    for (size_t n = r.n; n > 1; n >>= 1)
      ++bits;
    qreverse<<<qblocks(r.n), THREADS, 0, stream>>>(data, out + r.n, r.n, bits);
    for (size_t half = 1; half < r.n; half <<= 1)
      qinterpolate<<<qblocks(r.n / 2), THREADS, 0, stream>>>(data, r.n, half);
    QGPU(cudaMemcpyAsync(out, data, r.n * sizeof(M127Mont),
                         cudaMemcpyDeviceToDevice, stream));
    arena.download(output, out, 2 * r.n);
  } else if (r.opcode == 6) {
    size_t rate = size_t(1) << r.width, n = r.n * rate,
           table_size = (r.n - 1) * rate;
    auto input = arena.upload(0, r.a, r.n);
    auto table = arena.reserve<M127Mont>(1, table_size);
    auto host_table = static_cast<M127Mont *>(
        arena.host_buffer(1, table_size * sizeof(M127Mont)));
    auto levels = reinterpret_cast<const M127Mont *const *>(r.b);
    size_t level_index = 0, table_offset = 0;
    for (size_t half = rate; half < n; half <<= 1) {
      std::memcpy(host_table + table_offset, levels[level_index++],
                  half * sizeof(M127Mont));
      table_offset += half;
    }
    QGPU(cudaMemcpyAsync(table, host_table, table_size * sizeof(M127Mont),
                         cudaMemcpyHostToDevice, stream));
    auto data = arena.reserve<M127Mont>(2, n);
    auto reversed = arena.reserve<M127Mont>(3, n);
    qrepeat<<<qblocks(n), THREADS, 0, stream>>>(input, data, r.n, rate);
    size_t offset = 0;
    for (size_t half = rate; half < n; half <<= 1) {
      qencode_layer<<<qblocks(n / 2), THREADS, 0, stream>>>(
          data, table + offset, n, half);
      offset += half;
    }
    unsigned bits = 0;
    for (size_t k = n; k > 1; k >>= 1)
      ++bits;
    qreverse<<<qblocks(n), THREADS, 0, stream>>>(data, reversed, n, bits);
    arena.download(output, reversed, n);
  } else if (r.opcode == 7) {
    auto input = arena.upload(0, r.a, r.n);
    auto weights = arena.upload(1, r.b, r.n);
    auto out = arena.reserve<M127Mont>(2, r.n / 2);
    qfold<<<qblocks(r.n / 2), THREADS, 0, stream>>>(input, weights, out,
                                                    r.n / 2, r.scalar);
    arena.download(output, out, r.n / 2);
  } else if (r.opcode == 8) {
    auto eq = arena.upload(0, r.a, r.n);
    auto values = arena.upload(1, r.b, r.n);
    size_t n = r.n >> r.width;
    auto out = arena.reserve<M127Mont>(2, 2 * n + 3);
    if (r.width) {
      qbind<<<qblocks(n), THREADS, 0, stream>>>(eq, out, n, r.scalar, true);
      qbind<<<qblocks(n), THREADS, 0, stream>>>(values, out + n, n, r.scalar,
                                                true);
    } else {
      QGPU(cudaMemcpyAsync(out, eq, n * sizeof(M127Mont),
                           cudaMemcpyDeviceToDevice, stream));
      QGPU(cudaMemcpyAsync(out + n, values, n * sizeof(M127Mont),
                           cudaMemcpyDeviceToDevice, stream));
    }
    if (n > 1) {
      qinterpolate<<<qblocks(n / 2), THREADS, 0, stream>>>(out, n, 1);
      qinterpolate<<<qblocks(n / 2), THREADS, 0, stream>>>(out + n, n, 1);
      size_t blocks = qblocks(n / 2);
      auto partials = arena.reserve<M127Mont>(7, blocks * 3);
      qpi<<<blocks, THREADS, 0, stream>>>(out, out + n, partials, n);
      auto coeffs = qreduce_all(arena, partials, blocks, 3);
      QGPU(cudaMemcpyAsync(out + 2 * n, coeffs, 3 * sizeof(M127Mont),
                           cudaMemcpyDeviceToDevice, stream));
    } else
      for (size_t k = 0; k < 3; ++k)
        QGPU(cudaMemcpyAsync(out + 2 * n + k, out + n, sizeof(M127Mont),
                             cudaMemcpyDeviceToDevice, stream));
    arena.download(output, out, 2 * n + 3);
  } else if (r.opcode == 10) {
    auto input = arena.upload(0, r.a, r.n);
    auto out = arena.reserve<M127Mont>(1, r.n);
    unsigned bits = 0;
    for (size_t n = r.n; n > 1; n >>= 1)
      ++bits;
    qreverse<<<qblocks(r.n), THREADS, 0, stream>>>(input, out, r.n, bits);
    arena.download(output, out, r.n);
  } else
    throw std::runtime_error("unknown Quasar GPU vector operation");
  QGPU(cudaGetLastError());
}

struct QSumcheck {
  QArena *parent;
  QArena &arena;
  static QArena *acquire(QArena *parent) {
    if (parent->session_pool.empty())
      return new QArena();
    auto result = parent->session_pool.back();
    parent->session_pool.pop_back();
    return result;
  }
  explicit QSumcheck(QArena *parent)
      : parent(parent), arena(*acquire(parent)) {}
  ~QSumcheck() {
    cudaStreamSynchronize(arena.stream);
    parent->session_pool.push_back(&arena);
  }
  M127Mont *tables = nullptr, *next = nullptr, *constants = nullptr;
  QInstruction *program = nullptr;
  size_t stride = 0, len = 0, count = 0, program_len = 0;
};
__device__ M127Mont qprogram(const M127Mont *tables, size_t stride, size_t pair,
                             M127Mont t, const QInstruction *ops, size_t len,
                             const M127Mont *constants) {
  M127Mont stack[32];
  unsigned top = 0;
  for (size_t pc = 0; pc < len; ++pc) {
    QInstruction op = ops[pc];
    if (op.code == 0) {
      M127Mont a = tables[op.index * stride + 2 * pair],
               b = tables[op.index * stride + 2 * pair + 1];
      stack[top++] = add_mod(a, montgomery_mul(t, sub_mod(b, a)));
    } else if (op.code == 1)
      stack[top++] = constants[op.index];
    else if (op.code == 2) {
      M127Mont b = stack[--top];
      stack[top - 1] = add_mod(stack[top - 1], b);
    } else if (op.code == 3) {
      M127Mont b = stack[--top];
      stack[top - 1] = montgomery_mul(stack[top - 1], b);
    } else
      stack[top - 1] = sub_mod(M127Mont{0, 0}, stack[top - 1]);
  }
  return stack[0];
}
__global__ void qsc_round(const M127Mont *tables, size_t stride, size_t len,
                          const QInstruction *ops, size_t program_len,
                          const M127Mont *constants, M127Mont *partials,
                          unsigned degree) {
  extern __shared__ M127Mont shared[];
  M127Mont sums[9]{};
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < len / 2;
       i += size_t(gridDim.x) * blockDim.x)
    for (unsigned t = 0; t <= degree; ++t)
      sums[t] = add_mod(sums[t], qprogram(tables, stride, i, M127Mont{2 * t, 0},
                                          ops, program_len, constants));
  for (unsigned t = 0; t <= degree; ++t)
    shared[t * THREADS + threadIdx.x] = sums[t];
  __syncthreads();
  for (unsigned s = THREADS / 2; s; s >>= 1) {
    if (threadIdx.x < s)
      for (unsigned t = 0; t <= degree; ++t)
        shared[t * THREADS + threadIdx.x] =
            add_mod(shared[t * THREADS + threadIdx.x],
                    shared[t * THREADS + threadIdx.x + s]);
    __syncthreads();
  }
  if (threadIdx.x == 0)
    for (unsigned t = 0; t <= degree; ++t)
      partials[t * gridDim.x + blockIdx.x] = shared[t * THREADS];
}
__global__ void qsc_bind(const M127Mont *tables, M127Mont *next, size_t stride,
                         size_t len, size_t count, M127Mont r) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count * (len / 2); i += size_t(gridDim.x) * blockDim.x) {
    size_t table = i / (len / 2), j = i % (len / 2);
    M127Mont a = tables[table * stride + 2 * j],
             b = tables[table * stride + 2 * j + 1];
    next[table * stride + j] = add_mod(a, montgomery_mul(r, sub_mod(b, a)));
  }
}
__global__ void qsc_heads(const M127Mont *tables, M127Mont *out, size_t stride,
                          size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    out[i] = tables[i * stride];
}

__global__ void qgather_columns(const M127Mont *values, const size_t *indices,
                                M127Mont *output, size_t rows, size_t columns,
                                size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < rows * count; i += size_t(gridDim.x) * blockDim.x)
    output[i] = values[(i % rows) * columns + indices[i / rows]];
}
__global__ void qresident_rows(const M127Mont *values, const M127Mont *weights,
                               M127Mont *output, size_t rows, size_t columns,
                               size_t n) {
  for (size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x; j < n;
       j += size_t(gridDim.x) * blockDim.x) {
    M127Mont a{0, 0}, b{0, 0};
    for (size_t row = 0; row < rows; ++row) {
      M127Mont v = values[row * columns + j];
      a = add_mod(a, montgomery_mul(v, weights[row]));
      b = add_mod(b, montgomery_mul(v, weights[rows + row]));
    }
    output[j] = a;
    output[n + j] = b;
  }
}

void qvalidate_program(const QInstruction *ops, size_t len, size_t tables,
                       size_t constants) {
  size_t depth = 0;
  for (size_t i = 0; i < len; ++i) {
    auto op = ops[i];
    if (op.code == 0 || op.code == 1) {
      if (op.index >= (op.code == 0 ? tables : constants))
        throw std::runtime_error("GPU expression index out of bounds");
      if (++depth > 32)
        throw std::runtime_error("GPU expression stack exceeds 32 values");
    } else if (op.code == 2 || op.code == 3) {
      if (depth < 2)
        throw std::runtime_error("GPU expression stack underflow");
      --depth;
    } else if (op.code == 4) {
      if (!depth)
        throw std::runtime_error("GPU expression stack underflow");
    } else
      throw std::runtime_error("unknown GPU expression instruction");
  }
  if (depth != 1)
    throw std::runtime_error("GPU expression does not produce one result");
}
} // namespace

extern "C" void *quasar_gpu_create() {
  try {
    return new QArena();
  } catch (const std::exception &e) {
    set_error_text(e.what());
    return nullptr;
  }
}
extern "C" void quasar_gpu_destroy(void *raw) {
  delete static_cast<QArena *>(raw);
}
extern "C" int quasar_gpu_vector(void *raw, const QVectorRequest *request,
                                 M127Mont *output) {
  return qguard([&] {
    if (!raw || !request || !output)
      throw std::runtime_error("null GPU vector argument");
    qvector(*static_cast<QArena *>(raw), *request, output);
  });
}
extern "C" int quasar_gpu_tree(void *raw, const M127Mont *const *values,
                               size_t rows, size_t columns, size_t width,
                               uint8_t *output) {
  return qguard([&] {
    auto &arena = *static_cast<QArena *>(raw);
    size_t count = columns / width;
    auto input = arena.upload_rows(0, values, rows, columns);
    auto tree = arena.reserve<uint8_t>(1, (2 * count - 1) * 32);
    qhash_fields<<<qblocks(count), THREADS, 0, arena.stream>>>(
        input, tree, rows, columns, width);
    qtree_layers(tree, count, arena.stream);
    arena.download(output, tree, (2 * count - 1) * 32);
  });
}
extern "C" int quasar_gpu_upper(void *raw, const uint8_t *leaves, size_t count,
                                uint8_t *output) {
  return qguard([&] {
    auto &arena = *static_cast<QArena *>(raw);
    auto tree = arena.reserve<uint8_t>(0, (2 * count - 1) * 32);
    QGPU(cudaMemcpyAsync(tree, leaves, count * 32, cudaMemcpyHostToDevice,
                         arena.stream));
    qtree_layers(tree, count, arena.stream);
    arena.download(output, tree, (2 * count - 1) * 32);
  });
}
extern "C" void *
quasar_gpu_sc_create(void *context, const M127Mont *const *tables,
                     size_t table_count, const M127Mont *const *points,
                     size_t point_count, size_t vars,
                     const QInstruction *instructions, size_t instruction_count,
                     const M127Mont *constants, size_t constant_count) {
  QSumcheck *sc = nullptr;
  try {
    if (vars == 0 || vars >= sizeof(size_t) * 8)
      throw std::runtime_error("invalid GPU sumcheck dimension");
    qvalidate_program(instructions, instruction_count,
                      table_count + point_count, constant_count);
    sc = new QSumcheck(static_cast<QArena *>(context));
    sc->len = sc->stride = size_t(1) << vars;
    sc->count = table_count + point_count;
    sc->program_len = instruction_count;
    sc->tables = sc->arena.reserve<M127Mont>(0, sc->stride * sc->count);
    sc->next = sc->arena.reserve<M127Mont>(1, sc->stride * sc->count);
    sc->program = sc->arena.upload(2, instructions, instruction_count);
    sc->constants = sc->arena.upload(3, constants, constant_count);
    for (size_t i = 0; i < table_count; ++i)
      sc->arena.copy_to(sc->tables + i * sc->stride, tables[i], sc->stride,
                        i + 20);
    for (size_t i = 0; i < point_count; ++i)
      qtensor_build(sc->tables + (i + table_count) * sc->stride, points[i],
                    vars, false, sc->arena.stream);
    QGPU(cudaStreamSynchronize(sc->arena.stream));
    return sc;
  } catch (const std::exception &e) {
    set_error_text(e.what());
    delete sc;
    return nullptr;
  }
}
extern "C" int quasar_gpu_sc_round(void *raw, size_t degree, M127Mont *output) {
  return qguard([&] {
    auto &sc = *static_cast<QSumcheck *>(raw);
    if (sc.len < 2 || degree > 8)
      throw std::runtime_error("invalid GPU sumcheck round");
    size_t blocks = qblocks(sc.len / 2);
    auto partials = sc.arena.reserve<M127Mont>(7, blocks * (degree + 1));
    qsc_round<<<blocks, THREADS, (degree + 1) * THREADS * sizeof(M127Mont),
                sc.arena.stream>>>(sc.tables, sc.stride, sc.len, sc.program,
                                   sc.program_len, sc.constants, partials,
                                   unsigned(degree));
    auto result = qreduce_all(sc.arena, partials, blocks, degree + 1);
    sc.arena.download(output, result, degree + 1);
  });
}
extern "C" int quasar_gpu_sc_bind(void *raw, M127Mont r) {
  return qguard([&] {
    auto &sc = *static_cast<QSumcheck *>(raw);
    if (sc.len < 2)
      throw std::runtime_error("GPU sumcheck is already terminal");
    qsc_bind<<<qblocks(sc.count * (sc.len / 2)), THREADS, 0, sc.arena.stream>>>(
        sc.tables, sc.next, sc.stride, sc.len, sc.count, r);
    std::swap(sc.tables, sc.next);
    sc.len >>= 1;
    QGPU(cudaGetLastError());
  });
}
extern "C" int quasar_gpu_sc_finish(void *raw, M127Mont *output) {
  return qguard([&] {
    auto &sc = *static_cast<QSumcheck *>(raw);
    if (sc.len != 1)
      throw std::runtime_error("GPU sumcheck is not terminal");
    auto out = sc.arena.reserve<M127Mont>(4, sc.count);
    qsc_heads<<<qblocks(sc.count), THREADS, 0, sc.arena.stream>>>(
        sc.tables, out, sc.stride, sc.count);
    sc.arena.download(output, out, sc.count);
  });
}
extern "C" void quasar_gpu_sc_destroy(void *raw) {
  delete static_cast<QSumcheck *>(raw);
}

// The existing codeword allocation is retained. Hash leaves and every parent
// directly on device; do not bounce leaf digests through host memory.
extern "C" int quasar_gpu_commit_tree(void *raw, uint8_t *output,
                                      RawGpuMerkleTiming *timing) {
  return qguard([&] {
    auto &comm = *static_cast<DeviceCommitment *>(raw);
    size_t bytes = (2 * comm.columns - 1) * 32;
    if (!comm.merkle_tree)
      QGPU(cudaMalloc(reinterpret_cast<void **>(&comm.merkle_tree), bytes));
    QGPU(cudaEventRecord(comm.events[0]));
    hash_columns_blake2b256<<<(comm.columns + THREADS - 1) / THREADS,
                              THREADS>>>(comm.codewords, comm.merkle_tree,
                                         comm.rows, comm.columns);
    qtree_layers(comm.merkle_tree, comm.columns, nullptr);
    QGPU(cudaEventRecord(comm.events[1]));
    QGPU(cudaMemcpyAsync(output, comm.merkle_tree, bytes,
                         cudaMemcpyDeviceToHost));
    QGPU(cudaEventRecord(comm.events[2]));
    QGPU(cudaEventSynchronize(comm.events[2]));
    QGPU(cudaEventElapsedTime(&timing->column_hash_ms, comm.events[0],
                              comm.events[1]));
    QGPU(cudaEventElapsedTime(&timing->digest_device_to_host_ms, comm.events[1],
                              comm.events[2]));
    QGPU(cudaEventElapsedTime(&timing->total_cuda_ms, comm.events[0],
                              comm.events[2]));
  });
}

extern "C" int quasar_gpu_read_columns(void *raw, const size_t *indices,
                                       size_t count, M127Mont *output) {
  return qguard([&] {
    auto &comm = *static_cast<DeviceCommitment *>(raw);
    if (!count)
      return;
    if (comm.managed_codewords) {
      // Sparse openings touch managed pages across every row. Read these
      // directly on the host instead of faulting them into the device at once.
      QGPU(cudaStreamSynchronize(nullptr));
      for (size_t row = 0; row < comm.rows; ++row) {
        const auto *codeword = comm.codewords + row * comm.columns;
        for (size_t i = 0; i < count; ++i)
          output[i * comm.rows + row] = codeword[indices[i]];
      }
      return;
    }
    if (count > comm.batch_capacity) {
      if (comm.batch_indices) {
        QGPU(cudaFree(comm.batch_indices));
        comm.batch_indices = nullptr;
      }
      if (comm.batch_columns) {
        QGPU(cudaFree(comm.batch_columns));
        comm.batch_columns = nullptr;
      }
      comm.batch_capacity = 0;
      QGPU(cudaMalloc(reinterpret_cast<void **>(&comm.batch_indices),
                      count * sizeof(size_t)));
      QGPU(cudaMalloc(reinterpret_cast<void **>(&comm.batch_columns),
                      count * comm.rows * sizeof(M127Mont)));
      comm.batch_capacity = count;
    }
    QGPU(cudaMemcpyAsync(comm.batch_indices, indices, count * sizeof(size_t),
                         cudaMemcpyHostToDevice));
    qgather_columns<<<qblocks(count * comm.rows), THREADS>>>(
        comm.codewords, comm.batch_indices, comm.batch_columns, comm.rows,
        comm.columns, count);
    QGPU(cudaGetLastError());
    QGPU(cudaMemcpy(output, comm.batch_columns,
                    count * comm.rows * sizeof(M127Mont),
                    cudaMemcpyDeviceToHost));
  });
}

extern "C" int quasar_gpu_combine_rows(void *raw, size_t n, const M127Mont *a,
                                       const M127Mont *b, M127Mont *output) {
  return qguard([&] {
    auto &comm = *static_cast<DeviceCommitment *>(raw);
    if (!n || n > comm.columns)
      throw std::runtime_error("invalid resident message width");
    if (!comm.combine_weights)
      QGPU(cudaMalloc(reinterpret_cast<void **>(&comm.combine_weights),
                      2 * comm.rows * sizeof(M127Mont)));
    if (n > comm.combine_capacity) {
      if (comm.combine_output) {
        QGPU(cudaFree(comm.combine_output));
        comm.combine_output = nullptr;
      }
      if (comm.host_combined) {
        QGPU(cudaFreeHost(comm.host_combined));
        comm.host_combined = nullptr;
      }
      comm.combine_capacity = 0;
      QGPU(cudaMalloc(reinterpret_cast<void **>(&comm.combine_output),
                      2 * n * sizeof(M127Mont)));
      QGPU(cudaMallocHost(reinterpret_cast<void **>(&comm.host_combined),
                          2 * n * sizeof(M127Mont)));
      comm.combine_capacity = n;
    }
    QGPU(cudaMemcpyAsync(comm.combine_weights, a, comm.rows * sizeof(M127Mont),
                         cudaMemcpyHostToDevice));
    QGPU(cudaMemcpyAsync(comm.combine_weights + comm.rows, b,
                         comm.rows * sizeof(M127Mont), cudaMemcpyHostToDevice));
    qresident_rows<<<qblocks(n), THREADS>>>(
        comm.codewords, comm.combine_weights, comm.combine_output, comm.rows,
        comm.columns, n);
    QGPU(cudaGetLastError());
    QGPU(cudaMemcpy(comm.host_combined, comm.combine_output,
                    2 * n * sizeof(M127Mont), cudaMemcpyDeviceToHost));
    std::memcpy(output, comm.host_combined, 2 * n * sizeof(M127Mont));
  });
}
