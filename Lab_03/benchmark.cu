#include "benchmark.hpp"

#include "config.hpp"
#include "cuda_utils.hpp"
#include "matrix_kernels.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#ifdef __linux__
#include <sched.h>
#include <cerrno>
#include <cstring>
#endif

// ============================================================
// Внутренняя реализация benchmark
// ============================================================

namespace detail {

/**
 * @brief Возвращает текстовое представление статуса cuBLAS.
 *
 * Используется при выводе диагностических сообщений
 * в случае ошибки вызова библиотеки cuBLAS.
 *
 * @param status Код состояния cuBLAS.
 * @return Строковое имя соответствующего статуса.
 */
const char* cublasStatusName(cublasStatus_t status)
{
    switch (status) {
        case CUBLAS_STATUS_SUCCESS:          return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED:  return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED:     return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE:    return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH:    return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR:    return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR:   return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED:    return "CUBLAS_STATUS_NOT_SUPPORTED";
        case CUBLAS_STATUS_LICENSE_ERROR:    return "CUBLAS_STATUS_LICENSE_ERROR";
        default:                             return "CUBLAS_STATUS_UNKNOWN";
    }
}

/**
 * @brief Макрос для проверки статуса функции cuBLAS.
 *
 * @details Аналог CUDA_CHECK для cublasStatus_t: при ошибке бросает
 *          CudaError с именем статуса, файлом и строкой. Статус
 *          CUBLAS_STATUS_ALLOC_FAILED помечается признаком outOfMemory.
 *
 * @param call Вызов функции cuBLAS, возвращающей cublasStatus_t.
 *
 * @throws CudaError если статус отличен от CUBLAS_STATUS_SUCCESS.
 *
 * @hideinitializer
 */
#define CUBLAS_CHECK(call)                                                   \
    do {                                                                     \
        const cublasStatus_t status_ = (call);                               \
        if (status_ != CUBLAS_STATUS_SUCCESS) {                              \
            throw CudaError(                                                 \
                std::string("cuBLAS: ") + cublasStatusName(status_) +        \
                    " at " + __FILE__ + ":" + std::to_string(__LINE__),      \
                status_ == CUBLAS_STATUS_ALLOC_FAILED);                      \
        }                                                                    \
    } while (0)

namespace {

/**
 * @brief Выполняет умножение матриц средствами cuBLAS.
 *
 * @details Выбирает cublasSgemm для float и cublasDgemm для double
 *          на этапе компиляции.
 *
 *          Трюк с порядком операндов: row-major хранение матрицы X
 *          совпадает с column-major хранением X^T. Поэтому вместо
 *          C = A * B (row-major) вычисляется C^T = B^T * A^T
 *          (column-major), что даёт тот же буфер результата без
 *          транспонирования данных: операнды передаются в обратном
 *          порядке (сначала d_B, затем d_A), m = N (столбцы C),
 *          n = rows (строки C), k = N, lda = ldb = ldc = N.
 *
 * @tparam T Тип элементов матриц: float или double.
 * @param handle Инициализированный дескриптор cuBLAS.
 * @param N Число столбцов A и размерность B.
 * @param rows Количество обрабатываемых строк A и C.
 * @param d_A Указатель на A в памяти GPU.
 * @param d_B Указатель на B в памяти GPU.
 * @param d_C Указатель на C в памяти GPU.
 *
 * @throws CudaError при ошибке вызова cuBLAS.
 */
template <typename T>
void launchCublasGemm(
    cublasHandle_t handle,
    int N,
    int rows,
    const T* d_A,
    const T* d_B,
    T* d_C)
{
    const T alpha = T{1};
    const T beta  = T{0};

    if constexpr (std::is_same_v<T, float>) {
        CUBLAS_CHECK(cublasSgemm(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N, rows, N,
            &alpha,
            d_B, N,
            d_A, N,
            &beta,
            d_C, N
        ));
    }
    else if constexpr (std::is_same_v<T, double>) {
        CUBLAS_CHECK(cublasDgemm(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N, rows, N,
            &alpha,
            d_B, N,
            d_A, N,
            &beta,
            d_C, N
        ));
    }
    else {
        static_assert(
            std::is_same_v<T, float> || std::is_same_v<T, double>,
            "cuBLAS supports only float and double in this benchmark"
        );
    }
}

/**
 * @brief Запускает статически тайлированное ядро с фиксированным Tile.
 *
 * @details Вспомогательная функция диспетчеризации: размер статической
 *          shared memory — параметр шаблона, поэтому для каждого
 *          поддерживаемого размера блока нужна своя инстанциация.
 *
 * @tparam Tile Сторона тайла (2, 4, 8, 16 или 32).
 * @param grid Конфигурация решётки блоков.
 * @param stream CUDA stream для запуска.
 * @param d_A Матрица A в памяти GPU.
 * @param d_B Матрица B в памяти GPU.
 * @param d_C Матрица C в памяти GPU.
 * @param N Размер стороны B и число столбцов A.
 * @param rows Число обрабатываемых строк A и C.
 */
template <int Tile>
void launchStaticTiled(
    dim3 grid,
    cudaStream_t stream,
    const BASE_TYPE* d_A,
    const BASE_TYPE* d_B,
    BASE_TYPE* d_C,
    int N,
    int rows)
{
    matrixMultTiledStaticTpl<Tile><<<grid, dim3(Tile, Tile), 0, stream>>>(
        d_A, d_B, d_C, N, rows);
}

} // namespace

// ------------------------------------------------------------
// Вспомогательные функции
// ------------------------------------------------------------

bool isValidTime(double value)
{
    return std::isfinite(value) && value > 0.0;
}

bool isDoublePrecision(const std::string& precision)
{
    return precision == "f64";
}

double elapsedMilliseconds(Clock::time_point start, Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - start).count();
}

double eventElapsed(cudaEvent_t start, cudaEvent_t stop)
{
    float milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    return static_cast<double>(milliseconds);
}

cublasHandle_t sharedHandle()
{
    struct Holder {
        cublasHandle_t h = nullptr;
        Holder() { CUBLAS_CHECK(cublasCreate(&h)); }
        ~Holder() { if (h != nullptr) { cublasDestroy(h); } }
    };
    static Holder holder;
    return holder.h;
}

std::vector<cublasHandle_t>& streamHandlePool(int count)
{
    struct Pool {
        std::vector<cublasHandle_t> h;
        ~Pool() { for (auto x : h) { if (x != nullptr) { cublasDestroy(x); } } }
    };
    static Pool pool;
    while (static_cast<int>(pool.h.size()) < count) {
        cublasHandle_t handle = nullptr;
        CUBLAS_CHECK(cublasCreate(&handle));
        pool.h.push_back(handle);
    }
    return pool.h;
}

cudaError_t prefetchManaged(const void* ptr, std::size_t bytes, bool toCpu)
{
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    cudaMemLocation location{};
    location.type = toCpu ? cudaMemLocationTypeHost : cudaMemLocationTypeDevice;
    location.id   = toCpu ? 0 : device;
    return cudaMemPrefetchAsync(ptr, bytes, location, 0, nullptr);
#else
    return cudaMemPrefetchAsync(ptr, bytes, toCpu ? cudaCpuDeviceId : device, nullptr);
#endif
}

int g_blockSize = TILE_SIZE;

PinnedHostSet& pinnedHost()
{
    static PinnedHostSet set;
    return set;
}

PinnedHostSet& requirePinnedHost(
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    int N)
{
    PinnedHostSet& set = pinnedHost();
    if (set.N != N || set.srcA != A.data() || set.srcB != B.data() ||
        set.A.get() == nullptr) {
        throw std::logic_error(
            "Pinned host buffers are not prepared for N = " + std::to_string(N) +
            " (call preparePinnedHost() before Pinned strategies)");
    }
    return set;
}

void launchAlgorithm(
    Algorithm algorithm,
    const BASE_TYPE* d_A,
    const BASE_TYPE* d_B,
    BASE_TYPE* d_C,
    int N,
    int rows,
    cudaStream_t stream,
    cublasHandle_t handle)
{
    const int bs = g_blockSize;
    const dim3 block(bs, bs);
    const dim3 grid(
        (N + bs - 1) / bs,
        (rows + bs - 1) / bs
    );

    switch (algorithm) {
        case Algorithm::Naive:
            matrixMultNaive<<<grid, block, 0, stream>>>(
                d_A, d_B, d_C, N, rows
            );
            break;

        case Algorithm::StaticTiled:
            switch (bs) {
                case 2: launchStaticTiled<2>(grid, stream, d_A, d_B, d_C, N, rows); break;
                case 4: launchStaticTiled<4>(grid, stream, d_A, d_B, d_C, N, rows); break;
                case 8: launchStaticTiled<8>(grid, stream, d_A, d_B, d_C, N, rows); break;
                case 16: launchStaticTiled<16>(grid, stream, d_A, d_B, d_C, N, rows); break;
                case 32: launchStaticTiled<32>(grid, stream, d_A, d_B, d_C, N, rows); break;
                default:
                    throw std::invalid_argument(
                        "Unsupported block size: " + std::to_string(bs));
            }
            break;

        case Algorithm::DynamicTiled:
            matrixMultTiledDynamic<<<
                grid,
                block,
                2 * bs * bs * sizeof(BASE_TYPE),
                stream
            >>>(d_A, d_B, d_C, N, rows);
            break;

        case Algorithm::cuBLAS:
            if (handle == nullptr) {
                throw std::logic_error("cuBLAS handle is null");
            }

            launchCublasGemm<BASE_TYPE>(
                handle, N, rows, d_A, d_B, d_C
            );
            break;
    }

    CUDA_CHECK(cudaGetLastError());
}

DrainGuard::~DrainGuard()
{
    cudaWarn(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    for (cublasHandle_t handle : boundHandles) {
        if (cublasSetStream(handle, nullptr) != CUBLAS_STATUS_SUCCESS) {
            std::cerr << "Warning: cublasSetStream(nullptr) failed\n";
        }
    }
}

Timing runFullMatrix(
    Algorithm algorithm,
    MemoryStrategy strategy,
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    std::vector<BASE_TYPE>& C,
    int N)
{
    Timing timing{};

    cublasHandle_t handle = nullptr;
    if (algorithm == Algorithm::cuBLAS) {
        handle = sharedHandle();
    }

    const std::size_t matrixElements =
        static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
    const std::size_t matrixBytes = matrixElements * sizeof(BASE_TYPE);

    const bool usePinned = (strategy == MemoryStrategy::Pinned);
    const bool useManaged =
        strategy == MemoryStrategy::UnifiedPrefetch ||
        strategy == MemoryStrategy::UnifiedManaged;

    const BASE_TYPE* h_A = A.data();
    const BASE_TYPE* h_B = B.data();
    BASE_TYPE* h_C = C.data();

    if (usePinned) {
        PinnedHostSet& pinned = requirePinnedHost(A, B, N);
        h_A = pinned.A.get();
        h_B = pinned.B.get();
        h_C = pinned.C.get();
    }

    const auto totalStart = Clock::now();

    {
        CudaBuffer<BASE_TYPE, MemoryKind::Device> deviceA, deviceB, deviceC;
        CudaBuffer<BASE_TYPE, MemoryKind::Managed> managedA, managedB, managedC;
        CudaEvent kernelStart, kernelStop;
        DrainGuard drain;

        BASE_TYPE* d_A = nullptr;
        BASE_TYPE* d_B = nullptr;
        BASE_TYPE* d_C = nullptr;

        if (useManaged) {
            managedA.allocate(matrixElements);
            managedB.allocate(matrixElements);
            managedC.allocate(matrixElements);
            d_A = managedA.get();
            d_B = managedB.get();
            d_C = managedC.get();

            const auto fillStart = Clock::now();
            std::copy(A.begin(), A.end(), d_A);
            std::copy(B.begin(), B.end(), d_B);
            timing.h2d = elapsedMilliseconds(fillStart, Clock::now());

            if (strategy == MemoryStrategy::UnifiedPrefetch) {
                const auto prefetchStart = Clock::now();

                CUDA_CHECK(prefetchManaged(d_A, matrixBytes, false));
                CUDA_CHECK(prefetchManaged(d_B, matrixBytes, false));
                CUDA_CHECK(prefetchManaged(d_C, matrixBytes, false));
                CUDA_CHECK(cudaDeviceSynchronize());

                timing.h2d += elapsedMilliseconds(prefetchStart, Clock::now());
            }
        }
        else {
            deviceA.allocate(matrixElements);
            deviceB.allocate(matrixElements);
            deviceC.allocate(matrixElements);
            d_A = deviceA.get();
            d_B = deviceB.get();
            d_C = deviceC.get();

            CudaEvent h2dStart;
            CudaEvent h2dStop;

            CUDA_CHECK(cudaEventRecord(h2dStart.get()));

            CUDA_CHECK(cudaMemcpy(
                d_A, h_A, matrixBytes, cudaMemcpyHostToDevice
            ));

            CUDA_CHECK(cudaMemcpy(
                d_B, h_B, matrixBytes, cudaMemcpyHostToDevice
            ));

            CUDA_CHECK(cudaEventRecord(h2dStop.get()));
            CUDA_CHECK(cudaEventSynchronize(h2dStop.get()));

            timing.h2d = eventElapsed(h2dStart.get(), h2dStop.get());
        }

        CUDA_CHECK(cudaEventRecord(kernelStart.get()));

        launchAlgorithm(algorithm, d_A, d_B, d_C, N, N, nullptr, handle);

        CUDA_CHECK(cudaEventRecord(kernelStop.get()));
        CUDA_CHECK(cudaEventSynchronize(kernelStop.get()));

        timing.kernel = eventElapsed(kernelStart.get(), kernelStop.get());

        if (useManaged) {
            const auto downloadStart = Clock::now();

            if (strategy == MemoryStrategy::UnifiedPrefetch) {
                CUDA_CHECK(prefetchManaged(d_C, matrixBytes, true));
            }

            CUDA_CHECK(cudaDeviceSynchronize());

            std::copy(d_C, d_C + matrixElements, C.begin());

            timing.d2h = elapsedMilliseconds(downloadStart, Clock::now());
        }
        else {
            CudaEvent d2hStart;
            CudaEvent d2hStop;

            CUDA_CHECK(cudaEventRecord(d2hStart.get()));

            CUDA_CHECK(cudaMemcpy(
                h_C, d_C, matrixBytes, cudaMemcpyDeviceToHost
            ));

            CUDA_CHECK(cudaEventRecord(d2hStop.get()));
            CUDA_CHECK(cudaEventSynchronize(d2hStop.get()));

            timing.d2h = eventElapsed(d2hStart.get(), d2hStop.get());
        }
    }

    timing.total = elapsedMilliseconds(totalStart, Clock::now());

    if (usePinned) {
        std::copy(h_C, h_C + matrixElements, C.begin());
    }
    return timing;
}

double unionLength(std::vector<std::pair<double, double>> intervals)
{
    if (intervals.empty()) {
        return 0.0;
    }
    std::sort(intervals.begin(), intervals.end());
    double total = 0.0;
    double coveredUntil = -std::numeric_limits<double>::infinity();
    for (const auto& [begin, end] : intervals) {
        if (end <= begin) {
            continue;
        }
        if (end > coveredUntil) {
            total += end - std::max(begin, coveredUntil);
            coveredUntil = end;
        }
    }
    return total;
}

double spanLength(
    const std::vector<std::pair<double, double>>& intervals)
{
    if (intervals.empty()) {
        return 0.0;
    }

    double firstStart = intervals.front().first;
    double lastStop = intervals.front().second;

    for (const auto& [start, stop] : intervals) {
        firstStart = std::min(firstStart, start);
        lastStop = std::max(lastStop, stop);
    }

    return std::max(0.0, lastStop - firstStart);
}

Timing runStreaming(
    Algorithm algorithm,
    MemoryStrategy strategy,
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    std::vector<BASE_TYPE>& C,
    int N)
{
    Timing timing{};

    const int streamCount = std::min(NUM_STREAMS, N);
    const int rowsPerStream = (N + streamCount - 1) / streamCount;

    std::vector<cublasHandle_t> handles(streamCount, nullptr);
    if (algorithm == Algorithm::cuBLAS) {
        auto& pool = streamHandlePool(streamCount);
        for (int i = 0; i < streamCount; ++i) {
            handles[i] = pool[i];
        }
    }

    const bool usePinned = strategy == MemoryStrategy::PinnedStreams;
    const std::size_t matrixElements = static_cast<std::size_t>(N) * N;
    const std::size_t matrixBytes = matrixElements * sizeof(BASE_TYPE);

    const BASE_TYPE* hostA = A.data();
    const BASE_TYPE* hostB = B.data();
    BASE_TYPE* hostC = C.data();
    if (usePinned) {
        PinnedHostSet& pinned = requirePinnedHost(A, B, N);
        hostA = pinned.A.get();
        hostB = pinned.B.get();
        hostC = pinned.C.get();
    }

    std::vector<int> rowCounts(streamCount, 0);
    std::vector<std::size_t> offsets(streamCount, 0);
    for (int i = 0; i < streamCount; ++i) {
        const int rowOffset = i * rowsPerStream;
        rowCounts[i] = std::max(0, std::min(rowsPerStream, N - rowOffset));
        offsets[i] = static_cast<std::size_t>(rowOffset) * N;
    }

    const auto totalStart = Clock::now();
    CudaEvent bUploadStart;
    CudaEvent bUploadStop;

    {
        std::vector<CudaStream> streams(streamCount);
        std::vector<StreamEvents> events(streamCount);
        std::vector<StreamBuffers> buffers(streamCount);
        CudaEvent reference;

        CudaBuffer<BASE_TYPE, MemoryKind::Device> deviceB;
        DrainGuard drain;

        for (int i = 0; i < streamCount; ++i) {
            if (rowCounts[i] == 0) {
                continue;
            }
            const std::size_t elements = static_cast<std::size_t>(rowCounts[i]) * N;
            buffers[i].deviceA.allocate(elements);
            buffers[i].deviceC.allocate(elements);

            if (algorithm == Algorithm::cuBLAS) {
                CUBLAS_CHECK(cublasSetStream(handles[i], streams[i].get()));
                drain.boundHandles.push_back(handles[i]);
            }
        }

        deviceB.allocate(matrixElements);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(bUploadStart.get(), streams[0].get()));

        CUDA_CHECK(cudaMemcpyAsync(
            deviceB.get(),
            hostB,
            matrixBytes,
            cudaMemcpyHostToDevice,
            streams[0].get()
        ));

        CUDA_CHECK(cudaEventRecord(bUploadStop.get(), streams[0].get()));
        CUDA_CHECK(cudaEventSynchronize(bUploadStop.get()));

        const double bUploadTime =
            eventElapsed(bUploadStart.get(), bUploadStop.get());

        CUDA_CHECK(cudaEventRecord(reference.get(), streams[0].get()));
        for (int i = 1; i < streamCount; ++i) {
            CUDA_CHECK(cudaStreamWaitEvent(streams[i].get(), reference.get(), 0));
        }

        const auto chunkBytes = [&](int i) {
            return static_cast<std::size_t>(rowCounts[i]) * N * sizeof(BASE_TYPE);
        };

        const auto issueH2D = [&](int i) {
            const cudaStream_t stream = streams[i].get();
            CUDA_CHECK(cudaEventRecord(events[i].h2dStart.get(), stream));
            CUDA_CHECK(cudaMemcpyAsync(
                buffers[i].deviceA.get(),
                hostA + offsets[i],
                chunkBytes(i),
                cudaMemcpyHostToDevice,
                stream
            ));
            CUDA_CHECK(cudaEventRecord(events[i].h2dStop.get(), stream));
        };

        const auto issueKernel = [&](int i) {
            const cudaStream_t stream = streams[i].get();
            CUDA_CHECK(cudaEventRecord(events[i].kernelStart.get(), stream));
            launchAlgorithm(
                algorithm,
                buffers[i].deviceA.get(),
                deviceB.get(),
                buffers[i].deviceC.get(),
                N,
                rowCounts[i],
                stream,
                handles[i]
            );
            CUDA_CHECK(cudaEventRecord(events[i].kernelStop.get(), stream));
        };

        const auto issueD2H = [&](int i) {
            const cudaStream_t stream = streams[i].get();
            CUDA_CHECK(cudaEventRecord(events[i].d2hStart.get(), stream));
            CUDA_CHECK(cudaMemcpyAsync(
                hostC + offsets[i],
                buffers[i].deviceC.get(),
                chunkBytes(i),
                cudaMemcpyDeviceToHost,
                stream
            ));
            CUDA_CHECK(cudaEventRecord(events[i].d2hStop.get(), stream));
        };

        if constexpr (STREAMS_BREADTH_FIRST) {
            for (int i = 0; i < streamCount; ++i) {
                if (rowCounts[i] > 0) issueH2D(i);
            }
            for (int i = 0; i < streamCount; ++i) {
                if (rowCounts[i] > 0) issueKernel(i);
            }
            for (int i = 0; i < streamCount; ++i) {
                if (rowCounts[i] > 0) issueD2H(i);
            }
        }
        else {
            for (int i = 0; i < streamCount; ++i) {
                if (rowCounts[i] == 0) {
                    continue;
                }
                issueH2D(i);
                issueKernel(i);
                issueD2H(i);
            }
        }

        for (int i = 0; i < streamCount; ++i) {
            CUDA_CHECK(cudaStreamSynchronize(streams[i].get()));
        }

        std::vector<std::pair<double, double>> h2dIntervals;
        std::vector<std::pair<double, double>> kernelIntervals;
        std::vector<std::pair<double, double>> d2hIntervals;

        const auto at = [&](const CudaEvent& event) {
            return eventElapsed(reference.get(), event.get());
        };

        for (int i = 0; i < streamCount; ++i) {
            if (rowCounts[i] == 0) {
                continue;
            }
            h2dIntervals.emplace_back(
                at(events[i].h2dStart), at(events[i].h2dStop));
            kernelIntervals.emplace_back(
                at(events[i].kernelStart), at(events[i].kernelStop));
            d2hIntervals.emplace_back(
                at(events[i].d2hStart), at(events[i].d2hStop));
        }

        timing.h2d = bUploadTime + spanLength(h2dIntervals);
        timing.kernel = spanLength(kernelIntervals);
        timing.d2h = spanLength(d2hIntervals);
    }

    timing.total = elapsedMilliseconds(totalStart, Clock::now());

    if (usePinned) {
        std::copy(hostC, hostC + matrixElements, C.begin());
    }
    return timing;
}

#ifdef __linux__

CpuAffinityGuard::CpuAffinityGuard(int cpuId)
{
    if (cpuId < 0 || cpuId >= CPU_SETSIZE) {
        throw std::runtime_error("Invalid P-core CPU id");
    }

    CPU_ZERO(&oldMask_);

    if (sched_getaffinity(0, sizeof(oldMask_), &oldMask_) != 0) {
        throw std::runtime_error(
            std::string("sched_getaffinity failed: ") +
            std::strerror(errno)
        );
    }

    cpu_set_t newMask;
    CPU_ZERO(&newMask);
    CPU_SET(cpuId, &newMask);

    if (sched_setaffinity(0, sizeof(newMask), &newMask) != 0) {
        throw std::runtime_error(
            std::string("sched_setaffinity failed for CPU ") +
            std::to_string(cpuId) + ": " + std::strerror(errno)
        );
    }

    active_ = true;
}

CpuAffinityGuard::~CpuAffinityGuard()
{
    if (active_) {
        if (sched_setaffinity(0, sizeof(oldMask_), &oldMask_) != 0) {
            std::cerr << "Warning: failed to restore CPU affinity: "
                      << std::strerror(errno) << '\n';
        }
    }
}

#endif

} // namespace detail

// ============================================================
// Публичные функции benchmark.hpp
// ============================================================

const char* algorithmName(Algorithm algorithm)
{
    switch (algorithm) {
        case Algorithm::Naive:         return "Naive";
        case Algorithm::StaticTiled:   return "Static Tiled";
        case Algorithm::DynamicTiled:  return "Dynamic Tiled";
        case Algorithm::cuBLAS:        return "cuBLAS";
        default:                       return "Unknown";
    }
}

const char* strategyName(MemoryStrategy strategy)
{
    switch (strategy) {
        case MemoryStrategy::Pageable:         return "Pageable";
        case MemoryStrategy::Pinned:           return "Pinned";
        case MemoryStrategy::PageableStreams:  return "Pageable Streams";
        case MemoryStrategy::PinnedStreams:    return "Pinned Streams";
        case MemoryStrategy::UnifiedPrefetch:  return "Unified Prefetch";
        case MemoryStrategy::UnifiedManaged:   return "Unified Managed";
        default:                               return "Unknown";
    }
}

bool isUnifiedPrefetchSupported()
{
    int device = 0;
    cudaDeviceProp properties{};

    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    if (cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    return properties.concurrentManagedAccess != 0;
}

void printGPUInfo()
{
    int device = 0;
    cudaDeviceProp properties{};

    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

    int timeout = 0;
    int clockKHz = 0;
    int overlap = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&timeout, cudaDevAttrKernelExecTimeout, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&overlap, cudaDevAttrGpuOverlap, device));

    std::cout << "\n========== GPU INFORMATION ==========\n";
    std::cout << "Device: " << properties.name << '\n';
    std::cout << "Compute Capability: "
              << properties.major << "." << properties.minor << '\n';
    std::cout << "Global Memory: "
              << properties.totalGlobalMem / (1024.0 * 1024.0)
              << " MB\n";
    std::cout << "Shared memory per block: "
              << properties.sharedMemPerBlock << '\n';
    std::cout << "Registers per block: "
              << properties.regsPerBlock << '\n';
    std::cout << "Warp size: "
              << properties.warpSize << '\n';
    std::cout << "Memory pitch: "
              << properties.memPitch << '\n';
    std::cout << "Multiprocessors: "
              << properties.multiProcessorCount << '\n';
    std::cout << "Max Threads per Block: "
              << properties.maxThreadsPerBlock << '\n';
    std::cout << "Concurrent Managed Access: "
              << properties.concurrentManagedAccess << '\n';
    std::cout << "Pageable Memory Access: "
              << properties.pageableMemoryAccess << '\n';
    std::cout << "Max threads dimensions: "
              << properties.maxThreadsDim[0] << ' '
              << properties.maxThreadsDim[1] << ' '
              << properties.maxThreadsDim[2] << '\n';
    std::cout << "Max grid size: "
              << properties.maxGridSize[0] << ' '
              << properties.maxGridSize[1] << ' '
              << properties.maxGridSize[2] << '\n';
    std::cout << "Clock rate: " << clockKHz << '\n';
    std::cout << "Total constant memory: "
              << properties.totalConstMem << '\n';
    std::cout << "Texture alignment: "
              << properties.textureAlignment << '\n';
    std::cout << "Device overlap: " << overlap << '\n';
    std::cout << "Multiprocessor count: "
              << properties.multiProcessorCount << '\n';
    std::cout << "Kernel execution timeout enabled: "
              << (timeout ? "true" : "false") << '\n';
    std::cout << "=====================================\n\n";
}

double preparePinnedHost(
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    int N)
{
    const std::size_t elements =
        static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
    if (N <= 0 || A.size() != elements || B.size() != elements) {
        throw std::invalid_argument("preparePinnedHost: invalid matrix size");
    }

    releasePinnedHost();
    detail::PinnedHostSet& set = detail::pinnedHost();

    const auto start = detail::Clock::now();
    set.A.allocate(elements);
    set.B.allocate(elements);
    set.C.allocate(elements);
    std::copy(A.begin(), A.end(), set.A.get());
    std::copy(B.begin(), B.end(), set.B.get());
    std::fill(set.C.get(), set.C.get() + elements, BASE_TYPE{0});
    const double elapsed = detail::elapsedMilliseconds(start, detail::Clock::now());

    set.N = N;
    set.srcA = A.data();
    set.srcB = B.data();
    return elapsed;
}

void releasePinnedHost() noexcept
{
    detail::PinnedHostSet& set = detail::pinnedHost();
    set.N = 0;
    set.srcA = nullptr;
    set.srcB = nullptr;
    set.A.reset();
    set.B.reset();
    set.C.reset();
}

Timing runOneCase(
    Algorithm algorithm,
    MemoryStrategy strategy,
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    std::vector<BASE_TYPE>& C,
    int N)
{
    if (N <= 0) {
        throw std::invalid_argument("Matrix size must be positive");
    }

    const std::size_t expectedSize =
        static_cast<std::size_t>(N) * static_cast<std::size_t>(N);

    if (A.size() != expectedSize ||
        B.size() != expectedSize ||
        C.size() != expectedSize) {
        throw std::invalid_argument("Invalid matrix buffer size");
    }

    if (strategy == MemoryStrategy::Pinned ||
        strategy == MemoryStrategy::PinnedStreams) {
        detail::PinnedHostSet& pinned =
            detail::requirePinnedHost(A, B, N);
        std::fill(
            pinned.C.get(),
            pinned.C.get() + expectedSize,
            BASE_TYPE{0}
        );
    }

    switch (strategy) {
        case MemoryStrategy::Pageable:
        case MemoryStrategy::Pinned:
        case MemoryStrategy::UnifiedPrefetch:
        case MemoryStrategy::UnifiedManaged:
            return detail::runFullMatrix(
                algorithm, strategy, A, B, C, N
            );

        case MemoryStrategy::PageableStreams:
        case MemoryStrategy::PinnedStreams:
            return detail::runStreaming(
                algorithm, strategy, A, B, C, N
            );

        default:
            throw std::invalid_argument("Unknown memory strategy");
    }
}

double median(std::vector<double> values)
{
    if (values.empty()) {
        return 0.0;
    }

    std::sort(values.begin(), values.end());

    const std::size_t middle = values.size() / 2;

    if (values.size() % 2 == 0) {
        return (values[middle - 1] + values[middle]) / 2.0;
    }

    return values[middle];
}

double minimum(const std::vector<double>& values)
{
    if (values.empty()) {
        return 0.0;
    }

    return *std::min_element(values.begin(), values.end());
}

void writeCSVHeader(std::ofstream& file)
{
    file
        << "N,Block,ThreadsPerBlock,GridX,GridY,Precision,Strategy,Algorithm,"
        << "Status,Verified,Error,GPU_Name,CUDA_Version,"
        << "SM_count,FP32_cores_per_SM,FP64_cores_per_SM,GPU_clock_MHz,GPU_peak_TFLOPS,"
        << "CPU_Pcore_CPU_ID,CPU_Pcore_count,CPU_Pcore_clock_GHz,"
        << "CPU_Pcore_FP32_FLOPs_per_cycle,CPU_Pcore_FP64_FLOPs_per_cycle,"
        << "CPU_Pcore_FP32_peak_GFLOPS,CPU_Pcore_FP64_peak_GFLOPS,"
        << "CPU_Pcore_FP32_aggregate_GFLOPS,CPU_Pcore_FP64_aggregate_GFLOPS,"
        << "CPU_Ecore_CPU_ID,CPU_Ecore_count,CPU_Ecore_clock_GHz,"
        << "CPU_Ecore_FP32_FLOPs_per_cycle,CPU_Ecore_FP64_FLOPs_per_cycle,"
        << "CPU_Ecore_FP32_peak_GFLOPS,CPU_Ecore_FP64_peak_GFLOPS,"
        << "CPU_Ecore_FP32_aggregate_GFLOPS,CPU_Ecore_FP64_aggregate_GFLOPS,"
        << "FLOP_count,CPU_ms,CPU_GFLOPS,CPU_Pcore_PeakUtilization_pct,"
        << "H2D_ms,Kernel_ms,D2H_ms,TotalMedian_ms,TotalMin_ms,"
        << "SpeedupNaiveKernel,SpeedupNaiveTotal,"
        << "SpeedupPageableKernel,SpeedupPageableTotal,"
        << "SpeedupCPUKernel,SpeedupCPUTotal,"
        << "H2D_GBps,D2H_GBps,"
        << "GFLOPS_Kernel,GFLOPS_Total,TFLOPS_Kernel,TFLOPS_Total,"
        << "PeakUtilizationKernel_pct,PeakUtilizationTotal_pct\n";

    if (!file.flush()) {
        throw std::runtime_error("Cannot write CSV header");
    }
}

void writeCSVRow(
    std::ofstream& file,
    const BenchmarkResult& result,
    const GPUInfo& info)
{
    file << std::fixed << std::setprecision(6);

    const auto text = [&file](const std::string& value) {
        writeCSVString(file, value);
        file << ',';
    };
    const auto number = [&file](double value) {
        writeCSVNumber(file, value);
        file << ',';
    };
    const auto integer = [&file](long long value) {
        if (value > 0) {
            file << value;
        }
        file << ',';
    };

    integer(result.N);
    file << result.blockSize << ',';
    integer(result.threadsPerBlock);
    integer(result.gridX);
    integer(result.gridY);
    text(result.precision);
    text(result.strategy);
    text(result.algorithm);
    text(result.status);
    file << (result.verified ? "true" : "false") << ',';
    text(result.error);
    text(info.name);
    text(info.cudaVersion);

    integer(info.gpu.smCount);
    integer(info.gpu.fp32PerSM);
    integer(info.gpu.fp64PerSM);
    number(info.gpu.clockMHz);
    number(detail::isDoublePrecision(result.precision)
               ? info.gpu.peakFP64TFLOPS
               : info.gpu.peakFP32TFLOPS);

    const auto writeCpuCorePeak = [&](const peak::CpuCorePeak& core) {
        if (core.cpuId >= 0) {
            file << core.cpuId;
        }
        file << ',';

        integer(core.coreCount);
        number(core.clockGHz);
        integer(core.fp32FlopsPerCycle);
        integer(core.fp64FlopsPerCycle);
        number(core.peakFP32GFLOPS);
        number(core.peakFP64GFLOPS);
        number(core.aggregateFP32GFLOPS);
        number(core.aggregateFP64GFLOPS);
    };

    writeCpuCorePeak(info.cpu.pCore);
    writeCpuCorePeak(info.cpu.eCore);

    integer(static_cast<long long>(result.flopCount));
    number(result.cpuMs);
    number(result.cpuGflops);
    number(result.cpuPcorePeakUtilizationPct);

    number(result.h2dMedian);
    number(result.kernelMedian);
    number(result.d2hMedian);
    number(result.totalMedian);
    number(result.totalMin);

    number(result.speedupNaiveKernel);
    number(result.speedupNaiveTotal);
    number(result.speedupPageableKernel);
    number(result.speedupPageableTotal);
    number(result.speedupCPUKernel);
    number(result.speedupCPUTotal);

    number(result.h2dGBps);
    number(result.d2hGBps);

    number(result.gflopsKernel);
    number(result.gflopsTotal);
    number(result.tflopsKernel);
    number(result.tflopsTotal);

    number(result.peakUtilizationKernelPct);
    writeCSVNumber(file, result.peakUtilizationTotalPct);
    file << '\n';

    if (!file.flush()) {
        throw std::runtime_error("Cannot write CSV row (disk full?)");
    }
}

bool isSupportedBlockSize(int blockSize)
{
    return blockSize == 2 || blockSize == 4 || blockSize == 8 ||
           blockSize == 16 || blockSize == 32;
}

void setBlockSize(int blockSize)
{
    if (!isSupportedBlockSize(blockSize)) {
        throw std::invalid_argument(
            "Unsupported block size: " + std::to_string(blockSize));
    }
    detail::g_blockSize = blockSize;
}

int getBlockSize()
{
    return detail::g_blockSize;
}

double benchmarkCPU(
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    std::vector<BASE_TYPE>& C,
    int N,
    int cpuId)
{
#ifdef __linux__
    detail::CpuAffinityGuard affinity(cpuId);
#else
    (void)cpuId;
#endif
    if (N <= 0) {
        return 0.0;
    }

    const size_t matrixSize =
        static_cast<size_t>(N) * static_cast<size_t>(N);

    if (A.size() < matrixSize || B.size() < matrixSize) {
        std::cerr << "CPU benchmark error: invalid input matrix size\n";
        return 0.0;
    }

    C.resize(matrixSize);

    auto multiplyCPU = [&]() {
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                BASE_TYPE sum = static_cast<BASE_TYPE>(0);

                for (int k = 0; k < N; ++k) {
                    sum += A[
                        static_cast<size_t>(i) * N + k
                    ] * B[
                        static_cast<size_t>(k) * N + j
                    ];
                }

                C[
                    static_cast<size_t>(i) * N + j
                ] = sum;
            }
        }
    };

    for (int i = 0; i < NUM_WARMUP; ++i) {
        multiplyCPU();
    }

    std::vector<double> measurements;
    measurements.reserve(NUM_REPEATS);

    for (int i = 0; i < NUM_REPEATS; ++i) {
        const auto start = std::chrono::steady_clock::now();

        multiplyCPU();

        const auto stop = std::chrono::steady_clock::now();

        const double elapsedMs =
            std::chrono::duration<double, std::milli>(
                stop - start
            ).count();

        measurements.push_back(elapsedMs);
    }

    return median(measurements);
}

GPUInfo getGPUInfo()
{
    GPUInfo info;

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    info.name = properties.name;

    int runtimeVersion = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtimeVersion));
    info.cudaVersion = std::to_string(runtimeVersion / 1000) + "." +
                       std::to_string((runtimeVersion % 1000) / 10);

    info.gpu = peak::detectGpuPeak(device);
    info.cpu = peak::detectCpuPeak();
    if (info.cpu.pCore.coreCount <= 0) {
        std::cerr
            << "Warning: P-core CPU peak is unavailable; "
            << "GPU benchmark will continue.\n";
    }
    return info;
}

void writeCSVString(std::ofstream& file, const std::string& value)
{
    file << '"';

    for (char ch : value) {
        if (ch == '"') {
            file << "\"\"";
        }
        else if (ch == '\n' || ch == '\r') {
            file << ' ';
        }
        else {
            file << ch;
        }
    }

    file << '"';
}

void writeCSVNumber(std::ofstream& file, double value)
{
    if (detail::isValidTime(value)) {
        file << value;
    }
}

void calculateBenchmarkMetrics(
    std::vector<BenchmarkResult>& results,
    const GPUInfo& gpuInfo)
{
    for (auto& result : results) {
        const double n = static_cast<double>(result.N);
        result.flopCount = 2.0 * n * n * n;
        result.threadsPerBlock = result.blockSize * result.blockSize;

        const auto gflops = [&result](double timeMs) {
            return detail::isValidTime(timeMs)
                ? result.flopCount / (timeMs * 1.0e6)
                : 0.0;
        };
        const auto percent = [](double value, double peak) {
            return detail::isValidTime(peak) ? value / peak * 100.0 : 0.0;
        };
        const auto ratio = [](double base, double value) {
            return detail::isValidTime(base) && detail::isValidTime(value)
                ? base / value
                : 0.0;
        };

        result.cpuGflops = gflops(result.cpuMs);
        const double cpuPcorePeak =
            detail::isDoublePrecision(result.precision)
                ? gpuInfo.cpu.pCore.peakFP64GFLOPS
                : gpuInfo.cpu.pCore.peakFP32GFLOPS;

        result.cpuPcorePeakUtilizationPct =
            percent(result.cpuGflops, cpuPcorePeak);

        result.speedupNaiveKernel = 0.0;
        result.speedupNaiveTotal = 0.0;
        result.speedupPageableKernel = 0.0;
        result.speedupPageableTotal = 0.0;
        result.speedupCPUKernel = 0.0;
        result.speedupCPUTotal = 0.0;
        result.h2dGBps = 0.0;
        result.d2hGBps = 0.0;
        result.gflopsKernel = 0.0;
        result.gflopsTotal = 0.0;
        result.tflopsKernel = 0.0;
        result.tflopsTotal = 0.0;
        result.peakUtilizationKernelPct = 0.0;
        result.peakUtilizationTotalPct = 0.0;

        if (!result.verified) {
            continue;
        }

        result.gflopsKernel = gflops(result.kernelMedian);
        result.gflopsTotal = gflops(result.totalMedian);
        result.tflopsKernel = result.gflopsKernel / 1000.0;
        result.tflopsTotal = result.gflopsTotal / 1000.0;

        const double peakTflops =
            detail::isDoublePrecision(result.precision)
                ? gpuInfo.gpu.peakFP64TFLOPS
                : gpuInfo.gpu.peakFP32TFLOPS;

        result.peakUtilizationKernelPct =
            percent(result.tflopsKernel, peakTflops);
        result.peakUtilizationTotalPct =
            percent(result.tflopsTotal, peakTflops);

        result.speedupCPUKernel = ratio(result.cpuMs, result.kernelMedian);
        result.speedupCPUTotal = ratio(result.cpuMs, result.totalMedian);
        const double matrixBytes = n * n * sizeof(BASE_TYPE);
        if (detail::isValidTime(result.h2dMedian)) {
            result.h2dGBps =
                2.0 * matrixBytes / (result.h2dMedian * 1.0e6);
        }
        if (detail::isValidTime(result.d2hMedian)) {
            result.d2hGBps =
                matrixBytes / (result.d2hMedian * 1.0e6);
        }
    }

    // Calculate speedup relative to the Pageable memory strategy.
    for (auto& result : results) {
        if (!result.verified || result.status != "OK") {
            continue;
        }

        for (const auto& pageable : results) {
            if (pageable.strategy != "Pageable" ||
                !pageable.verified ||
                pageable.status != "OK" ||
                pageable.N != result.N ||
                pageable.blockSize != result.blockSize ||
                pageable.precision != result.precision ||
                pageable.algorithm != result.algorithm) {
                continue;
            }

            if (detail::isValidTime(pageable.kernelMedian) &&
                detail::isValidTime(result.kernelMedian)) {
                result.speedupPageableKernel =
                    pageable.kernelMedian / result.kernelMedian;
            }

            if (detail::isValidTime(pageable.totalMedian) &&
                detail::isValidTime(result.totalMedian)) {
                result.speedupPageableTotal =
                    pageable.totalMedian / result.totalMedian;
            }

            break;
        }
    }

    // Calculate speedup relative to the Naive algorithm.
    for (auto& result : results) {
        if (!result.verified || result.status != "OK") {
            continue;
        }

        const int naiveBlockSize =
            result.algorithm == "cuBLAS"
                ? TILE_SIZE
                : result.blockSize;

        for (const auto& naive : results) {
            if (naive.algorithm != "Naive" ||
                !naive.verified ||
                naive.status != "OK" ||
                naive.N != result.N ||
                naive.blockSize != naiveBlockSize ||
                naive.precision != result.precision ||
                naive.strategy != result.strategy) {
                continue;
            }

            if (detail::isValidTime(naive.kernelMedian) &&
                detail::isValidTime(result.kernelMedian)) {
                result.speedupNaiveKernel =
                    naive.kernelMedian / result.kernelMedian;
            }

            if (detail::isValidTime(naive.totalMedian) &&
                detail::isValidTime(result.totalMedian)) {
                result.speedupNaiveTotal =
                    naive.totalMedian / result.totalMedian;
            }

            break;
        }
    }
}