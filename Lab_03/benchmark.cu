/**
 * @file benchmark.cu
 * @brief Реализация функций тестирования производительности CUDA-алгоритмов.
 *
 * @details Содержит реализацию запуска алгоритмов умножения матриц,
 *          измерения времени выполнения, управления CUDA streams,
 *          работы с различными стратегиями памяти и сохранения
 *          результатов экспериментов. Полные описания публичного API —
 *          в benchmark.hpp.
 *
 * @author F.A.S.T. DEVELOPMENT aka Ямщиков Владимир, группа 26162.
 * @date 02.12.2026.
 * @version 3.1.
 */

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
// cuBLAS error handling
// ============================================================
namespace {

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

/** @brief Монотонные часы для измерений на стороне CPU. */
using Clock = std::chrono::steady_clock;

/** @brief Проверяет, является ли время (или метрика) допустимым значением. */
bool isValidTime(double value)
{
    return std::isfinite(value) && value > 0.0;
}

/** @brief Проверяет, относится ли точность к FP64. */
bool isDoublePrecision(const std::string& precision)
{
    return precision == "f64";
}

/**
 * @brief Вычисляет продолжительность интервала времени в миллисекундах.
 *
 * Использует монотонные часы std::chrono::steady_clock.
 *
 * @param start Начальная временная отметка.
 * @param end Конечная временная отметка.
 * @return Продолжительность интервала в миллисекундах.
 */
double elapsedMilliseconds(Clock::time_point start, Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - start).count();
}

/**
 * @brief Получает длительность CUDA-операции по двум событиям.
 *
 * Предполагается, что оба события уже записаны в CUDA stream,
 * а операция между ними завершена.
 *
 * @param start Начальное CUDA-событие.
 * @param stop Конечное CUDA-событие.
 * @return Время между событиями в миллисекундах.
 * @throws CudaError если события не готовы или несовместимы.
 */
double eventElapsed(cudaEvent_t start, cudaEvent_t stop)
{
    float milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    return static_cast<double>(milliseconds);
}

/**
 * @brief Разделяемый cuBLAS-handle: создаётся один раз, чтобы cublasCreate
 *        и ленивая инициализация не попадали в каждое измерение.
 *
 * @return Дескриптор cuBLAS с временем жизни до завершения программы.
 * @note Разрушается статическим деструктором при выходе из программы.
 */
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

/**
 * @brief Пул handle'ов, по одному на CUDA stream (создаётся один раз).
 *
 * @param count Требуемое количество handle'ов.
 * @return Вектор дескрипторов; при повторных вызовах только дополняется.
 *
 * @note Отдельный handle на stream позволяет привязать cuBLAS к потоку
 *       через cublasSetStream без гонок между потоками выполнения.
 */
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

/**
 * @brief Prefetch managed-памяти на GPU (toCpu=false) или на CPU (toCpu=true).
 *
 * @details Сигнатура cudaMemPrefetchAsync зависит от версии CUDA, а не от ОС:
 *          в CUDA 13 принимается cudaMemLocation + flags.
 *
 * @param ptr Указатель на managed-буфер.
 * @param bytes Размер перемещаемой области в байтах.
 * @param toCpu true — миграция на CPU, false — на текущий GPU.
 * @return Код cudaError_t (проверяется вызывающей стороной).
 */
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

/// Текущий размер блока; по умолчанию берётся из config.hpp.
int g_blockSize = TILE_SIZE;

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

/**
 * @brief Выполняет умножение матриц выбранным алгоритмом.
 *
 * @param algorithm Выбранный алгоритм.
 * @param d_A Указатель на матрицу A в памяти GPU.
 * @param d_B Указатель на матрицу B в памяти GPU.
 * @param d_C Указатель на матрицу результата в памяти GPU.
 * @param N Размер квадратной матрицы B и число столбцов A.
 * @param rows Число обрабатываемых строк матриц A и C.
 * @param stream CUDA stream, в котором выполняется операция.
 * @param handle cuBLAS handle; используется только для алгоритма cuBLAS.
 *
 * @throws std::invalid_argument при неподдерживаемом размере блока.
 * @throws std::logic_error если для cuBLAS не передан handle.
 * @throws CudaError при ошибке запуска (cudaGetLastError).
 *
 * @note DynamicTiled запрашивает 2 * bs^2 * sizeof(BASE_TYPE) байт
 *       динамической shared memory. cuBLAS конфигурацию блока выбирает
 *       сам. cudaGetLastError ловит ошибки запуска; ошибки исполнения
 *       проявятся при последующей синхронизации.
 */
void launchAlgorithm(
    Algorithm algorithm,
    const BASE_TYPE* d_A,
    const BASE_TYPE* d_B,
    BASE_TYPE* d_C,
    int N,
    int rows,
    cudaStream_t stream,
    cublasHandle_t handle = nullptr)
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

/**
 * @brief RAII-обёртка: Дожидается завершения всех операций GPU при выходе из области.
 *
 * @details Объявляется после буферов, поэтому разрушается раньше них: при
 *          ошибке память не освобождается, пока ею пользуется асинхронная
 *          операция. cuBLAS-handle'ы отвязываются от удаляемых streams.
 */
struct DrainGuard {
    /// Handle'ы, привязанные к удаляемым streams (для cublasSetStream(nullptr)).
    std::vector<cublasHandle_t> boundHandles;

    ~DrainGuard()
    {
        cudaWarn(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        for (cublasHandle_t handle : boundHandles) {
            if (cublasSetStream(handle, nullptr) != CUBLAS_STATUS_SUCCESS) {
                std::cerr << "Warning: cublasSetStream(nullptr) failed\n";
            }
        }
    }
};

/**
 * @brief Выполняет умножение матриц, полностью размещая рабочие данные
 *        в соответствующих буферах памяти GPU.
 *
 * @details Поддерживаются стратегии Pageable, Pinned, UnifiedPrefetch
 *          и UnifiedManaged.
 *
 *          H2D и D2H для Pageable/Pinned содержат только передачу между
 *          CPU и GPU. Выделение pinned-буферов, копирование в них и обратно,
 *          выделение и освобождение ресурсов GPU входят в Total.
 *          Создание cuBLAS-handle не входит.
 *
 * @param algorithm Алгоритм умножения матриц.
 * @param strategy Стратегия управления памятью.
 * @param A Входная матрица A размера N x N.
 * @param B Входная матрица B размера N x N.
 * @param[out] C Выходная матрица C размера N x N.
 * @param N Размерность квадратных матриц.
 * @return Структура с измеренными временами выполнения стадий.
 *
 * @throws CudaError при ошибке CUDA или cuBLAS.
 */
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

    const auto totalStart = Clock::now();

    // Область видимости ресурсов: их освобождение входит в Total.
    {
        const std::size_t matrixElements =
            static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
        const std::size_t matrixBytes = matrixElements * sizeof(BASE_TYPE);

        const bool usePinned = (strategy == MemoryStrategy::Pinned);
        const bool useManaged =
            strategy == MemoryStrategy::UnifiedPrefetch ||
            strategy == MemoryStrategy::UnifiedManaged;

        CudaBuffer<BASE_TYPE, MemoryKind::PinnedHost> pinnedA, pinnedB, pinnedC;
        CudaBuffer<BASE_TYPE, MemoryKind::Device> deviceA, deviceB, deviceC;
        CudaBuffer<BASE_TYPE, MemoryKind::Managed> managedA, managedB, managedC;
        CudaEvent kernelStart, kernelStop;
        DrainGuard drain;

        const BASE_TYPE* h_A = A.data();
        const BASE_TYPE* h_B = B.data();
        BASE_TYPE* h_C = C.data();

        if (usePinned) {
            pinnedA.allocate(matrixElements);
            pinnedB.allocate(matrixElements);
            pinnedC.allocate(matrixElements);

            std::copy(A.begin(), A.end(), pinnedA.get());
            std::copy(B.begin(), B.end(), pinnedB.get());

            h_A = pinnedA.get();
            h_B = pinnedB.get();
            h_C = pinnedC.get();
        }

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

            const auto transferStart = Clock::now();

            CUDA_CHECK(cudaMemcpy(d_A, h_A, matrixBytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_B, h_B, matrixBytes, cudaMemcpyHostToDevice));
            // Для pageable-памяти cudaMemcpy может вернуться до конца DMA.
            CUDA_CHECK(cudaDeviceSynchronize());

            timing.h2d = elapsedMilliseconds(transferStart, Clock::now());
        }

        CUDA_CHECK(cudaEventRecord(kernelStart.get()));

        launchAlgorithm(algorithm, d_A, d_B, d_C, N, N, nullptr, handle);

        CUDA_CHECK(cudaEventRecord(kernelStop.get()));
        CUDA_CHECK(cudaEventSynchronize(kernelStop.get()));

        timing.kernel = eventElapsed(kernelStart.get(), kernelStop.get());

        const auto downloadStart = Clock::now();

        if (useManaged) {
            if (strategy == MemoryStrategy::UnifiedPrefetch) {
                CUDA_CHECK(prefetchManaged(d_C, matrixBytes, true));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::copy(d_C, d_C + matrixElements, C.begin());
            timing.d2h = elapsedMilliseconds(downloadStart, Clock::now());
        }
        else {
            CUDA_CHECK(cudaMemcpy(h_C, d_C, matrixBytes, cudaMemcpyDeviceToHost));
            timing.d2h = elapsedMilliseconds(downloadStart, Clock::now());

            if (usePinned) {
                std::copy(h_C, h_C + matrixElements, C.begin());
            }
        }
    }

    timing.total = elapsedMilliseconds(totalStart, Clock::now());
    return timing;
}

/**
 * @brief Суммарная длина объединения интервалов (перекрытия считаются раз).
 *
 * @param intervals Пары (начало, конец) в общей шкале времени, мс.
 * @return Длина объединения; вырожденные интервалы (end <= begin) игнорируются.
 */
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

/** @brief Набор CUDA-событий для одного stream для измерения стадий. */
struct StreamEvents {
    CudaEvent h2dStart, h2dStop;       ///< Границы передачи чанка A (H2D).
    CudaEvent kernelStart, kernelStop; ///< Границы участка ядра.
    CudaEvent d2hStart, d2hStop;       ///< Границы передачи чанка C (D2H).
};

/** @brief Набор буферов (Device и Pinned) для одного stream. */
struct StreamBuffers {
    CudaBuffer<BASE_TYPE, MemoryKind::Device> deviceA, deviceC; ///< Чанки A и C в памяти GPU.
    CudaBuffer<BASE_TYPE, MemoryKind::PinnedHost> pinnedA, pinnedC; ///< Pinned-копии (только PinnedStreams).
};

/**
 * @brief Выполняет умножение матриц с разделением A и C на части
 *        и распределением вычислений между несколькими CUDA streams.
 *
 * @details Матрица B передаётся на GPU один раз и используется всеми streams.
 *          Число строк на поток: ceil(N / streamCount). Все потоки
 *          стартуют от общей временной точки (reference event +
 *          cudaStreamWaitEvent), чтобы интервалы ядер можно было
 *          объединить в одной шкале.
 *
 *          H2D и D2H — максимальные длительности соответствующих передач
 *          среди streams (для H2D плюс передача B). Kernel — суммарное
 *          время, в течение которого выполнялся хотя бы один из участков
 *          ядра (объединение интервалов). Максимум по streams здесь не
 *          годится: при последовательном выполнении ядер на одном GPU
 *          он завышал бы GFLOPS почти в NUM_STREAMS раз.
 *
 * @param algorithm Алгоритм умножения матриц.
 * @param strategy PageableStreams или PinnedStreams.
 * @param A Входная матрица A размера N x N.
 * @param B Входная матрица B размера N x N.
 * @param[out] C Выходная матрица C размера N x N.
 * @param N Размерность квадратных матриц.
 * @return Структура с измеренными временами выполнения стадий.
 *
 * @throws CudaError при ошибке CUDA или cuBLAS.
 *
 * @note Для pageable-памяти cudaMemcpyAsync фактически выполняется
 *       синхронно (через staging-буфер драйвера), поэтому реальное
 *       перекрытие передач и вычислений достигается только
 *       в PinnedStreams.
 */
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

    const auto totalStart = Clock::now();

    {
        const bool usePinned = strategy == MemoryStrategy::PinnedStreams;
        const std::size_t matrixElements = static_cast<std::size_t>(N) * N;
        const std::size_t matrixBytes = matrixElements * sizeof(BASE_TYPE);

        std::vector<CudaStream> streams(streamCount);
        std::vector<StreamEvents> events(streamCount);
        std::vector<StreamBuffers> buffers(streamCount);
        CudaEvent reference;

        CudaBuffer<BASE_TYPE, MemoryKind::Device> deviceB;
        CudaBuffer<BASE_TYPE, MemoryKind::PinnedHost> pinnedB;
        DrainGuard drain;

        const BASE_TYPE* hostB = B.data();
        if (usePinned) {
            pinnedB.allocate(matrixElements);
            std::copy(B.begin(), B.end(), pinnedB.get());
            hostB = pinnedB.get();
        }

        std::vector<int> rowCounts(streamCount, 0);
        std::vector<std::size_t> offsets(streamCount, 0);

        for (int i = 0; i < streamCount; ++i) {
            const int rowOffset = i * rowsPerStream;
            const int rows = std::max(0, std::min(rowsPerStream, N - rowOffset));
            rowCounts[i] = rows;
            offsets[i] = static_cast<std::size_t>(rowOffset) * N;

            if (rows == 0) {
                continue;
            }

            const std::size_t elements = static_cast<std::size_t>(rows) * N;
            if (usePinned) {
                buffers[i].pinnedA.allocate(elements);
                buffers[i].pinnedC.allocate(elements);
                std::copy(A.data() + offsets[i], A.data() + offsets[i] + elements,
                          buffers[i].pinnedA.get());
            }
            buffers[i].deviceA.allocate(elements);
            buffers[i].deviceC.allocate(elements);

            if (algorithm == Algorithm::cuBLAS) {
                CUBLAS_CHECK(cublasSetStream(handles[i], streams[i].get()));
                drain.boundHandles.push_back(handles[i]);
            }
        }

        deviceB.allocate(matrixElements);
        CUDA_CHECK(cudaDeviceSynchronize());

        const auto bUploadStart = Clock::now();
        CUDA_CHECK(cudaMemcpyAsync(deviceB.get(), hostB, matrixBytes,
                                   cudaMemcpyHostToDevice, streams[0].get()));
        CUDA_CHECK(cudaStreamSynchronize(streams[0].get()));
        const double bUploadTime =
            elapsedMilliseconds(bUploadStart, Clock::now());

        // Общая точка отсчёта для интервалов ядер.
        CUDA_CHECK(cudaEventRecord(reference.get(), streams[0].get()));

        // Гарантируем, что все остальные streams начнут работу
        // только после фиксации общей временной точки.
        for (int i = 1; i < streamCount; ++i) {
            CUDA_CHECK(cudaStreamWaitEvent(
                streams[i].get(),
                reference.get(),
                0
            ));
        }

        for (int i = 0; i < streamCount; ++i) {
            const int rows = rowCounts[i];
            if (rows == 0) {
                continue;
            }

            const cudaStream_t stream = streams[i].get();
            const BASE_TYPE* hostA = usePinned
                ? buffers[i].pinnedA.get()
                : A.data() + offsets[i];
            BASE_TYPE* hostC = usePinned
                ? buffers[i].pinnedC.get()
                : C.data() + offsets[i];

            const std::size_t chunkBytes =
                static_cast<std::size_t>(rows) * N * sizeof(BASE_TYPE);

            CUDA_CHECK(cudaEventRecord(events[i].h2dStart.get(), stream));
            CUDA_CHECK(cudaMemcpyAsync(buffers[i].deviceA.get(), hostA, chunkBytes,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaEventRecord(events[i].h2dStop.get(), stream));
            CUDA_CHECK(cudaEventRecord(events[i].kernelStart.get(), stream));

            launchAlgorithm(algorithm, buffers[i].deviceA.get(), deviceB.get(),
                            buffers[i].deviceC.get(), N, rows, stream, handles[i]);

            CUDA_CHECK(cudaEventRecord(events[i].kernelStop.get(), stream));
            CUDA_CHECK(cudaEventRecord(events[i].d2hStart.get(), stream));
            CUDA_CHECK(cudaMemcpyAsync(hostC, buffers[i].deviceC.get(), chunkBytes,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaEventRecord(events[i].d2hStop.get(), stream));
        }

        for (int i = 0; i < streamCount; ++i) {
            CUDA_CHECK(cudaStreamSynchronize(streams[i].get()));
        }

        double maxH2D = 0.0;
        double maxD2H = 0.0;
        std::vector<std::pair<double, double>> kernelIntervals;

        for (int i = 0; i < streamCount; ++i) {
            if (rowCounts[i] == 0) {
                continue;
            }
            maxH2D = std::max(maxH2D, eventElapsed(
                events[i].h2dStart.get(), events[i].h2dStop.get()));
            maxD2H = std::max(maxD2H, eventElapsed(
                events[i].d2hStart.get(), events[i].d2hStop.get()));
            kernelIntervals.emplace_back(
                eventElapsed(reference.get(), events[i].kernelStart.get()),
                eventElapsed(reference.get(), events[i].kernelStop.get()));
        }

        timing.h2d = bUploadTime + maxH2D;
        timing.kernel = unionLength(std::move(kernelIntervals));
        timing.d2h = maxD2H;

        if (usePinned) {
            for (int i = 0; i < streamCount; ++i) {
                if (rowCounts[i] == 0) {
                    continue;
                }
                const std::size_t elements =
                    static_cast<std::size_t>(rowCounts[i]) * N;
                std::copy(buffers[i].pinnedC.get(),
                          buffers[i].pinnedC.get() + elements,
                          C.begin() + static_cast<std::ptrdiff_t>(offsets[i]));
            }
        }
    }

    timing.total = elapsedMilliseconds(totalStart, Clock::now());
    return timing;
}

} // namespace

// ============================================================
// Публичные функции benchmark.hpp
// ============================================================

/** @brief Возвращает название алгоритма для вывода и CSV (реализация). */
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

/** @brief Возвращает название стратегии памяти для вывода и CSV (реализация). */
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

/**
 * @brief Проверяет поддержку concurrent managed access текущим GPU.
 *
 * @note Ошибки запросов не бросаются: состояние сбрасывается
 *       cudaGetLastError, возвращается false.
 */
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

/**
 * @brief Выводит информацию о текущем CUDA-устройстве.
 *
 * @note Часть полей убрана из cudaDeviceProp в CUDA 13, поэтому
 *       таймаут, частота и overlap читаются через cudaDeviceGetAttribute.
 */
void printGPUInfo()
{
    int device = 0;
    cudaDeviceProp properties{};

    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

    // Эти поля убраны из cudaDeviceProp в CUDA 13, поэтому читаются атрибутами.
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
              << properties.maxThreadsDim[0] << ' ' << properties.maxThreadsDim[1] << ' ' << properties.maxThreadsDim[2] <<'\n';
    std::cout << "Max grid size: "
              << properties.maxGridSize[0] << ' ' << properties.maxGridSize[1] << ' ' << properties.maxGridSize[2] <<'\n';
    std::cout << "Clock rate: "
              << clockKHz << '\n';
    std::cout << "Total constant memory: "
              << properties.totalConstMem << '\n';
    std::cout << "Texture alignment: "
              << properties.textureAlignment << '\n';
    std::cout << "Device overlap: "
              << overlap << '\n';
    std::cout << "Multiprocessor count: "
              << properties.multiProcessorCount << '\n';
    std::cout << "Kernel execution timeout enabled: "
              << (timeout ? "true" : "false") << '\n';
    std::cout << "=====================================\n\n";
}

/**
 * @brief Диспетчеризация одного эксперимента по стратегии памяти.
 *
 * @note Полные матрицы -> runFullMatrix; потоковые стратегии -> runStreaming.
 */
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

    switch (strategy) {
        case MemoryStrategy::Pageable:
        case MemoryStrategy::Pinned:
        case MemoryStrategy::UnifiedPrefetch:
        case MemoryStrategy::UnifiedManaged:
            return runFullMatrix(
                algorithm, strategy, A, B, C, N
            );

        case MemoryStrategy::PageableStreams:
        case MemoryStrategy::PinnedStreams:
            return runStreaming(
                algorithm, strategy, A, B, C, N
            );

        default:
            throw std::invalid_argument("Unknown memory strategy");
    }
}

/** @brief Медиана набора измерений (реализация; см. benchmark.hpp). */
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

/** @brief Минимум набора измерений (реализация; см. benchmark.hpp). */
double minimum(const std::vector<double>& values)
{
    if (values.empty()) {
        return 0.0;
    }

    return *std::min_element(values.begin(), values.end());
}

/** @brief Записывает строку заголовков CSV-файла (реализация). */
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

/**
 * @brief Записывает результаты одного эксперимента в CSV-файл.
 * @throws std::runtime_error если запись не удалась (например, диск заполнен).
 */
void writeCSVRow(
    std::ofstream& file,
    const BenchmarkResult& result,
    const GPUInfo& info
) {
    file << std::fixed << std::setprecision(6);

    const auto text = [&file](const std::string& value) {
        writeCSVString(file, value);
        file << ',';
    };
    const auto number = [&file](double value) {
        writeCSVNumber(file, value);
        file << ',';
    };
    // Целые значения пишутся без дробной части; 0 - пустое поле.
    const auto integer = [&file](long long value) {
        if (value > 0) {
            file << value;
        }
        file << ',';
    };

    integer(result.N);
    integer(result.blockSize);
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
    number(isDoublePrecision(result.precision)
               ? info.gpu.peakFP64TFLOPS
               : info.gpu.peakFP32TFLOPS);

    const auto writeCpuCorePeak = [&](const CpuCorePeak& core) {
        // -1 означает неизвестный CPU ID, 0 — полноценный CPU ID.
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

/** @brief Проверяет допустимость размера CUDA-блока (реализация). */
bool isSupportedBlockSize(int blockSize)
{
    return blockSize == 2 || blockSize == 4 || blockSize == 8 ||
    blockSize == 16 || blockSize == 32;
}

/** @brief Задаёт размер CUDA-блока (реализация; см. benchmark.hpp). */
void setBlockSize(int blockSize)
{
    if (!isSupportedBlockSize(blockSize)) {
        throw std::invalid_argument(
            "Unsupported block size: " + std::to_string(blockSize));
    }
    g_blockSize = blockSize;
}

/** @brief Возвращает текущий размер CUDA-блока (реализация). */
int getBlockSize()
{
    return g_blockSize;
}

#ifdef __linux__

/**
 * @brief RAII-обёртка для временного изменения CPU affinity (привязки к ядру).
 *
 * @details На время замера CPU-бенчмарка поток закрепляется на указанном
 *          ядре (обычно самом быстром P-core), чтобы планировщик не
 *          переносил его между ядрами разной производительности.
 *          Исходная маска affinity восстанавливается в деструкторе.
 */
class CpuAffinityGuard {
public:
    /**
     * @brief Закрепляет текущий поток на cpuId.
     * @param cpuId Номер логического CPU (0 <= cpuId < CPU_SETSIZE).
     * @throws std::runtime_error при некорректном id или ошибке sched_*.
     */
    explicit CpuAffinityGuard(int cpuId)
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

    CpuAffinityGuard(const CpuAffinityGuard&) = delete;
    CpuAffinityGuard& operator=(const CpuAffinityGuard&) = delete;

    /** @brief Восстанавливает исходную маску affinity (без исключений). */
    ~CpuAffinityGuard()
    {
        if (active_) {
            if (sched_setaffinity(0, sizeof(oldMask_), &oldMask_) != 0) {
                std::cerr << "Warning: failed to restore CPU affinity: "
                          << std::strerror(errno) << '\n';
            }
        }
    }

private:
    cpu_set_t oldMask_{}; ///< Исходная маска affinity для восстановления.
    bool active_ = false; ///< true, если привязка была успешно установлена.
};

#endif

/**
 * @brief Измеряет время последовательного CPU-умножения (реализация).
 *
 * @note Накопление в BASE_TYPE (не double, как в computeCPU-эталоне):
 *       baseline должен отражать реальную скорость наивного кода.
 *       Выделение C выполняется вне измеряемого участка; прогрев —
 *       NUM_WARMUP запусков, измерения — NUM_REPEATS, результат — медиана.
 */
double benchmarkCPU(
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    std::vector<BASE_TYPE>& C,
    int N,
    int cpuId
) {
#ifdef __linux__
    // Привязка действует на время функции; прежняя маска
    // восстанавливается автоматически при выходе.
    CpuAffinityGuard affinity(cpuId);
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

    // Выделение памяти выполняется вне измеряемого участка.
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

    // Прогрев CPU.
    for (int i = 0; i < NUM_WARMUP; ++i) {
        multiplyCPU();
    }

    std::vector<double> measurements;
    measurements.reserve(NUM_REPEATS);

    // Измерительные запуски.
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

/**
 * @brief Собирает характеристики GPU и пики (реализация).
 *
 * @note Версия CUDA форматируется как major.minor из cudaRuntimeGetVersion
 *       (например, 12060 -> "12.6").
 */
GPUInfo getGPUInfo() {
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

    info.gpu = detectGpuPeak(device);
    info.cpu = detectCpuPeak();
    return info;
}

/** @brief Записывает строку CSV с экранированием (реализация). */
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

/** @brief Записывает числовое поле CSV (реализация; 0/NaN/Inf -> пусто). */
void writeCSVNumber(std::ofstream& file, double value)
{
    if (isValidTime(value)) {
        file << value;
    }
}

/**
 * @brief Рассчитывает производные метрики всех алгоритмов (реализация).
 *
 * @note Три прохода: (1) абсолютные метрики каждой строки — GFLOPS,
 *       доля пика, speedup CPU, пропускная способность; (2) speedup
 *       относительно Naive в той же конфигурации; (3) speedup
 *       относительно Pageable для той же пары N/Algorithm.
 *       Строки с verified = false сохраняются без производных метрик.
 */
void calculateBenchmarkMetrics(
    std::vector<BenchmarkResult>& results,
    const GPUInfo& gpuInfo
) {
    for (auto& result : results) {
        const double n = static_cast<double>(result.N);
        result.flopCount = 2.0 * n * n * n;
        result.threadsPerBlock = result.blockSize * result.blockSize;

        // GFLOPS = FLOP / (мс * 1e6).
        const auto gflops = [&result](double timeMs) {
            return isValidTime(timeMs) ? result.flopCount / (timeMs * 1.0e6) : 0.0;
        };
        const auto percent = [](double value, double peak) {
            return isValidTime(peak) ? value / peak * 100.0 : 0.0;
        };
        const auto ratio = [](double base, double value) {
            return isValidTime(base) && isValidTime(value) ? base / value : 0.0;
        };

        // Метрики CPU не зависят от проверки результата GPU.
        result.cpuGflops = gflops(result.cpuMs);
        const double cpuPcorePeak =
            isDoublePrecision(result.precision)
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

        // Недостоверные результаты сохраняются без производных метрик.
        if (!result.verified) {
            continue;
        }

        result.gflopsKernel = gflops(result.kernelMedian);
        result.gflopsTotal = gflops(result.totalMedian);
        result.tflopsKernel = result.gflopsKernel / 1000.0;
        result.tflopsTotal = result.gflopsTotal / 1000.0;

        const double peakTflops = isDoublePrecision(result.precision)
            ? gpuInfo.gpu.peakFP64TFLOPS
            : gpuInfo.gpu.peakFP32TFLOPS;
        result.peakUtilizationKernelPct = percent(result.tflopsKernel, peakTflops);
        result.peakUtilizationTotalPct = percent(result.tflopsTotal, peakTflops);

        result.speedupCPUKernel = ratio(result.cpuMs, result.kernelMedian);
        result.speedupCPUTotal = ratio(result.cpuMs, result.totalMedian);

        // Пропускная способность имеет смысл только для явных копирований
        // целых матриц: H2D передаёт A и B, D2H - матрицу C.
        if (result.strategy == "Pageable" || result.strategy == "Pinned") {
            const double matrixBytes = n * n * sizeof(BASE_TYPE);
            if (isValidTime(result.h2dMedian)) {
                result.h2dGBps = 2.0 * matrixBytes / (result.h2dMedian * 1.0e6);
            }
            if (isValidTime(result.d2hMedian)) {
                result.d2hGBps = matrixBytes / (result.d2hMedian * 1.0e6);
            }
        }
    }

    for (auto& result : results) {
        if (!result.verified) {
            continue;
        }

        for (const auto& naive : results) {
            if (naive.algorithm != "Naive" || !naive.verified ||
                naive.N != result.N || naive.blockSize != result.blockSize ||
                naive.precision != result.precision ||
                naive.strategy != result.strategy) {
                continue;
            }
            if (isValidTime(naive.kernelMedian) && isValidTime(result.kernelMedian)) {
                result.speedupNaiveKernel = naive.kernelMedian / result.kernelMedian;
            }
            if (isValidTime(naive.totalMedian) && isValidTime(result.totalMedian)) {
                result.speedupNaiveTotal = naive.totalMedian / result.totalMedian;
            }
            break;
        }
    }

    // Сравнение стратегий памяти с соответствующей строкой Pageable.
    // Поиск выполняется по тому же N, Block, Precision и Algorithm.
    for (auto& result : results) {
        if (!result.verified || result.status != "OK") {
            continue;
        }

        for (const auto& pageable : results) {
            if (pageable.strategy != "Pageable" ||
                !pageable.verified || pageable.status != "OK" ||
                pageable.N != result.N ||
                pageable.blockSize != result.blockSize ||
                pageable.precision != result.precision ||
                pageable.algorithm != result.algorithm) {
                continue;
            }

            if (isValidTime(pageable.kernelMedian) &&
                isValidTime(result.kernelMedian)) {
                result.speedupPageableKernel =
                    pageable.kernelMedian / result.kernelMedian;
            }
            if (isValidTime(pageable.totalMedian) &&
                isValidTime(result.totalMedian)) {
                result.speedupPageableTotal =
                    pageable.totalMedian / result.totalMedian;
            }
            break;
        }
    }
}