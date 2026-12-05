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
 * @brief Закреплённые (pinned) host-буферы входных и выходной матриц.
 *
 * @details Выделяются и заполняются один раз на размер N функцией
 *          preparePinnedHost() — вне измеряемого участка. Стратегии Pinned
 *          и PinnedStreams передают данные прямо из этих буферов и в них.
 *
 *          Почему не внутри замера: cudaMallocHost/cudaFreeHost — очень
 *          дорогие операции (ОС закрепляет каждую страницу; для 3 x 256 МиБ
 *          это сотни миллисекунд), а std::copy из std::vector в pinned-буфер
 *          и обратно добавляет ещё ~1.5 ГБ проходов по памяти. Ускорение
 *          передачи от pinned-памяти (~2x) на этом фоне незаметно, поэтому
 *          прежняя версия показывала Pinned медленнее Pageable. В реальной
 *          программе pinned-буфер выделяется один раз и данные формируются
 *          сразу в нём, а затем он многократно переиспользуется.
 */
struct PinnedHostSet {
    CudaBuffer<BASE_TYPE, MemoryKind::PinnedHost> A, B, C; ///< Матрицы A, B, C.
    int N = 0;                 ///< Размер, для которого подготовлены буферы; 0 — нет.
    const BASE_TYPE* srcA = nullptr; ///< Источник A (для контроля соответствия).
    const BASE_TYPE* srcB = nullptr; ///< Источник B (для контроля соответствия).
};

/** @brief Единственный набор pinned-буферов текущего N. */
PinnedHostSet& pinnedHost()
{
    static PinnedHostSet set;
    return set;
}

/**
 * @brief Возвращает pinned-буферы, подготовленные для этих A, B и N.
 * @throws std::logic_error если preparePinnedHost() не вызывалась для них.
 */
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
 *          CPU и GPU. Выделение и освобождение ресурсов GPU входят в Total.
 *          Pinned-буферы host-стороны готовятся заранее (preparePinnedHost)
 *          и в Total не входят — так же, как не входит выделение и
 *          заполнение std::vector для Pageable. Создание cuBLAS-handle
 *          не входит.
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

    const std::size_t matrixElements =
        static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
    const std::size_t matrixBytes = matrixElements * sizeof(BASE_TYPE);

    const bool usePinned = (strategy == MemoryStrategy::Pinned);
    const bool useManaged =
        strategy == MemoryStrategy::UnifiedPrefetch ||
        strategy == MemoryStrategy::UnifiedManaged;

    // Host-буферы выбираются до начала замера: для Pinned это заранее
    // выделенные и заполненные pinned-буферы (без копирования в замере).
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

    // Область видимости ресурсов: их освобождение входит в Total.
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
        }
    }

    timing.total = elapsedMilliseconds(totalStart, Clock::now());

    // Только для проверки корректности (verifyResult работает с std::vector):
    // результат уже лежит в pinned-буфере, копия в C в замер не входит.
    if (usePinned) {
        std::copy(h_C, h_C + matrixElements, C.begin());
    }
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

/**
 * @brief Набор device-буферов для одного stream.
 *
 * @note Pinned host-буферы на stream больше не выделяются: чанк строк A и C
 *       — это непрерывный участок общей pinned-матрицы (preparePinnedHost),
 *       поэтому передачи идут прямо по смещению в ней.
 */
struct StreamBuffers {
    CudaBuffer<BASE_TYPE, MemoryKind::Device> deviceA, deviceC; ///< Чанки A и C в памяти GPU.
};

/**
 * @brief Выполняет умножение матриц с разделением A и C на части
 *        и распределением вычислений между несколькими CUDA streams.
 *
 * @details Матрица B передаётся на GPU один раз и используется всеми streams.
 *          Число строк на поток: ceil(N / streamCount). Все потоки
 *          стартуют от общей временной точки (reference event +
 *          cudaStreamWaitEvent), чтобы интервалы можно было объединить
 *          в одной шкале.
 *
 *          Порядок постановки операций задаётся STREAMS_BREADTH_FIRST
 *          (config.hpp). При breadth-first сначала ставятся все H2D, затем
 *          все ядра, затем все D2H. Так копирование чанка i+1 не стоит
 *          в очереди драйвера за ядром чанка i — это важно для Windows
 *          (WDDM), где команды разных streams отправляются на GPU пакетами
 *          в порядке постановки. Зависимости внутри stream сохраняются.
 *
 *          Метрики (все — объединение интервалов в общей шкале, т.е.
 *          настенное время, в течение которого шла хотя бы одна операция
 *          данного вида, включая ожидание своей очереди копирования):
 *          - H2D = передача B + объединение интервалов H2D чанков A;
 *          - Kernel = объединение интервалов ядер;
 *          - D2H = объединение интервалов D2H чанков C.
 *          Так H2D и D2H сопоставимы с полноматричными стратегиями (передаётся
 *          тот же объём), а не занижены в NUM_STREAMS раз, как при максимуме
 *          по одному чанку. Из-за перекрытия стадий их сумма может быть
 *          больше Total — это и есть выигрыш от streams.
 *
 *          Total — от начала создания streams/событий/device-буферов до их
 *          освобождения. Pinned host-буферы готовятся заранее и в Total
 *          не входят (см. preparePinnedHost).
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
 *       синхронно относительно хоста (через staging-буфер драйвера),
 *       поэтому реальное перекрытие передач и вычислений достигается
 *       только в PinnedStreams.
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

    const bool usePinned = strategy == MemoryStrategy::PinnedStreams;
    const std::size_t matrixElements = static_cast<std::size_t>(N) * N;
    const std::size_t matrixBytes = matrixElements * sizeof(BASE_TYPE);

    // Host-источники/приёмники выбираются до замера (без копирований).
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

        const auto bUploadStart = Clock::now();
        CUDA_CHECK(cudaMemcpyAsync(deviceB.get(), hostB, matrixBytes,
                                   cudaMemcpyHostToDevice, streams[0].get()));
        CUDA_CHECK(cudaStreamSynchronize(streams[0].get()));
        const double bUploadTime =
            elapsedMilliseconds(bUploadStart, Clock::now());

        // Общая точка отсчёта для интервалов всех streams.
        CUDA_CHECK(cudaEventRecord(reference.get(), streams[0].get()));
        for (int i = 1; i < streamCount; ++i) {
            CUDA_CHECK(cudaStreamWaitEvent(streams[i].get(), reference.get(), 0));
        }

        const auto chunkBytes = [&](int i) {
            return static_cast<std::size_t>(rowCounts[i]) * N * sizeof(BASE_TYPE);
        };

        // Три стадии одного stream; вызываются в порядке STREAMS_BREADTH_FIRST.
        const auto issueH2D = [&](int i) {
            const cudaStream_t stream = streams[i].get();
            CUDA_CHECK(cudaEventRecord(events[i].h2dStart.get(), stream));
            CUDA_CHECK(cudaMemcpyAsync(buffers[i].deviceA.get(), hostA + offsets[i],
                                       chunkBytes(i), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaEventRecord(events[i].h2dStop.get(), stream));
        };
        const auto issueKernel = [&](int i) {
            const cudaStream_t stream = streams[i].get();
            CUDA_CHECK(cudaEventRecord(events[i].kernelStart.get(), stream));
            launchAlgorithm(algorithm, buffers[i].deviceA.get(), deviceB.get(),
                            buffers[i].deviceC.get(), N, rowCounts[i], stream, handles[i]);
            CUDA_CHECK(cudaEventRecord(events[i].kernelStop.get(), stream));
        };
        const auto issueD2H = [&](int i) {
            const cudaStream_t stream = streams[i].get();
            CUDA_CHECK(cudaEventRecord(events[i].d2hStart.get(), stream));
            CUDA_CHECK(cudaMemcpyAsync(hostC + offsets[i], buffers[i].deviceC.get(),
                                       chunkBytes(i), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaEventRecord(events[i].d2hStop.get(), stream));
        };

        if constexpr (STREAMS_BREADTH_FIRST) {
            for (int i = 0; i < streamCount; ++i) { if (rowCounts[i] > 0) issueH2D(i); }
            for (int i = 0; i < streamCount; ++i) { if (rowCounts[i] > 0) issueKernel(i); }
            for (int i = 0; i < streamCount; ++i) { if (rowCounts[i] > 0) issueD2H(i); }
        } else {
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

        std::vector<std::pair<double, double>> h2dIntervals, kernelIntervals, d2hIntervals;
        const auto at = [&](const CudaEvent& event) {
            return eventElapsed(reference.get(), event.get());
        };

        for (int i = 0; i < streamCount; ++i) {
            if (rowCounts[i] == 0) {
                continue;
            }
            h2dIntervals.emplace_back(at(events[i].h2dStart), at(events[i].h2dStop));
            kernelIntervals.emplace_back(at(events[i].kernelStart), at(events[i].kernelStop));
            d2hIntervals.emplace_back(at(events[i].d2hStart), at(events[i].d2hStop));
        }

        timing.h2d = bUploadTime + unionLength(std::move(h2dIntervals));
        timing.kernel = unionLength(std::move(kernelIntervals));
        timing.d2h = unionLength(std::move(d2hIntervals));
    }

    timing.total = elapsedMilliseconds(totalStart, Clock::now());

    // Только для проверки корректности: копия pinned C в std::vector вне замера.
    if (usePinned) {
        std::copy(hostC, hostC + matrixElements, C.begin());
    }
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

/** @brief Подготовка pinned-буферов (реализация; см. benchmark.hpp). */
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
    PinnedHostSet& set = pinnedHost();

    const auto start = Clock::now();
    set.A.allocate(elements);
    set.B.allocate(elements);
    set.C.allocate(elements);
    std::copy(A.begin(), A.end(), set.A.get());
    std::copy(B.begin(), B.end(), set.B.get());
    std::fill(set.C.get(), set.C.get() + elements, BASE_TYPE{0});
    const double elapsed = elapsedMilliseconds(start, Clock::now());

    set.N = N;
    set.srcA = A.data();
    set.srcB = B.data();
    return elapsed;
}

/** @brief Освобождение pinned-буферов (реализация; см. benchmark.hpp). */
void releasePinnedHost() noexcept
{
    PinnedHostSet& set = pinnedHost();
    set.N = 0;
    set.srcA = nullptr;
    set.srcB = nullptr;
    set.A.reset();
    set.B.reset();
    set.C.reset();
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

    // measureCase обнуляет C перед каждым запуском, чтобы проверка не прошла
    // на результате прошлого запуска. Для pinned-стратегий результат пишется
    // в pinned C, поэтому обнуляем и его — вне замера.
    if (strategy == MemoryStrategy::Pinned ||
        strategy == MemoryStrategy::PinnedStreams) {
        PinnedHostSet& pinned = requirePinnedHost(A, B, N);
        std::fill(pinned.C.get(), pinned.C.get() + expectedSize, BASE_TYPE{0});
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
    if (info.cpu.pCore.coreCount <= 0) {
        std::cerr
            << "Warning: P-core CPU peak is unavailable; "
            << "GPU benchmark will continue.\n";
    }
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

/**
 * @file main.cu
 * @brief Точка входа лабораторной работы №3.
 *
 * @details Поддерживает два режима:
 *          1. Полный бенчмарк без аргументов командной строки.
 *          2. Одиночный запуск для указанного размера матрицы.
 *
 * @author F.A.S.T. DEVELOPMENT aka Ямщиков Владимир, группа 26162.
 * @date 02.12.2026.
 * @version 3.1.
 */

#include "config.hpp"
#include "matrix_kernels.hpp"
#include "benchmark.hpp"
#include "cuda_utils.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

/** @brief Максимальный размер матрицы в режиме одиночного запуска. */
constexpr int MAX_SINGLE_MATRIX_SIZE = 16384;

/**
 * @brief Максимальный N для замера CPU по умолчанию.
 *
 * @details Наивный однопоточный алгоритм на N = 8192 с повторами занимает
 *          часы. Переопределяется LAB_CPU_MAX_N (0 — пропустить CPU-замер).
 */
constexpr int DEFAULT_CPU_BASELINE_MAX_N = 2048;

/** @name Коды завершения. */
///@{
constexpr int EXIT_FATAL = 1;    ///< Продолжать невозможно.
constexpr int EXIT_PARTIAL = 2;  ///< Прогон завершён, часть случаев с ошибкой.
///@}

/** @brief Название точности для CSV ("f32" / "f64"). */
constexpr const char* kPrecisionName =
    std::is_same_v<BASE_TYPE, float> ? "f32" : "f64";

/**
 * @brief Преобразует строку в положительное целое число.
 *
 * @param text Исходная строка.
 * @param[out] value Переменная для сохранения результата.
 * @return true, если строка целиком содержит корректное положительное число.
 */
bool parsePositiveInt(std::string_view text, int& value) {
    if (text.empty()) {
        return false;
    }

    int parsedValue = 0;

    const auto result = std::from_chars(
        text.data(),
        text.data() + text.size(),
        parsedValue
    );

    if (result.ec != std::errc{} ||
        result.ptr != text.data() + text.size() ||
        parsedValue <= 0) {
        return false;
    }

    value = parsedValue;
    return true;
}

/**
 * @brief Выводит справку по использованию программы.
 *
 * @param executable Имя исполняемого файла.
 */
void printUsage(const char* executable) {
    std::cout
    << "\nCUDA Matrix Multiplication Benchmark\n\n"
    << "Usage:\n"
    << " " << executable << "\n"
    << " Full benchmark over MATRIX_SIZES, default block size (" << TILE_SIZE << ").\n\n"
    << " " << executable << " N [BLOCK_SIZE]\n"
    << " Single run for matrix size N.\n\n"
    << " " << executable << " all [BLOCK_SIZE]\n"
    << " Full benchmark over MATRIX_SIZES.\n\n"
    << " " << executable << " --list-sizes\n"
    << " Print MATRIX_SIZES (used by benchmark scripts).\n\n"
    << " " << executable << " --help\n"
    << " Show this help message.\n\n"
    << "Constraints:\n"
    << " 1 <= N <= " << MAX_SINGLE_MATRIX_SIZE << "\n"
    << " BLOCK_SIZE in {2, 4, 8, 16, 32}, default " << TILE_SIZE << ".\n\n"
    << "Examples:\n"
    << " " << executable << " 2048 16\n"
    << " " << executable << " all 32\n\n"
    << "Environment:\n"
    << " LAB_CPU_MAX_N           largest N for CPU baseline (default "
    << DEFAULT_CPU_BASELINE_MAX_N << ", 0 = skip)\n"
    << " LAB_CPU_PCORE_CPU, LAB_CPU_PCORE_CLOCK_GHZ,\n"
    << " LAB_CPU_PCORE_FP32_FLOPS_PER_CYCLE, LAB_CPU_PCORE_FP64_FLOPS_PER_CYCLE\n"
    << " LAB_CPU_ECORE_*         same overrides for E-cores\n"
    << " LAB_GPU_CLOCK_MHZ, LAB_GPU_FP32_PER_SM, LAB_GPU_FP64_PER_SM\n\n"
    << "Exit codes: 0 - OK, 1 - fatal error, 2 - some cases failed.\n";
}

/**
 * @brief Разбирает аргументы командной строки.
 *
 * @param argc Количество аргументов.
 * @param argv Массив аргументов.
 * @param[out] matrixSizes Набор размеров матриц для запуска.
 * @param[out] singleRun Признак одиночного режима.
 * @param[out] blockSize Выбранный размер CUDA-блока.
 * @return true, если аргументы корректны и запуск можно продолжать.
 */
bool parseArguments(
    int argc,
    char** argv,
    std::vector<int>& matrixSizes,
    bool& singleRun,
    int& blockSize
) {
    singleRun = false;
    blockSize = TILE_SIZE;
    matrixSizes.assign(
        std::begin(MATRIX_SIZES),
        std::end(MATRIX_SIZES)
    );

    if (argc == 1) {
        return true;
    }

    const std::string_view first = argv[1];

    if (argc == 2 && (first == "--help" || first == "-h")) {
        printUsage(argv[0]);
        return false;
    }

    if (argc > 3) {
        std::cerr << "Error: invalid number of arguments.\n";
        printUsage(argv[0]);
        return false;
    }

    if (first != "all") {
        int N = 0;

        if (!parsePositiveInt(first, N)) {
            std::cerr << "Error: N must be a positive integer or 'all'.\n";
            printUsage(argv[0]);
            return false;
        }

        if (N > MAX_SINGLE_MATRIX_SIZE) {
            std::cerr << "Error: N must not exceed "
                    << MAX_SINGLE_MATRIX_SIZE << ".\n";
            return false;
        }

        singleRun = true;
        matrixSizes.assign(1, N);
    }

    if (argc == 3) {
        int requested = 0;

        if (!parsePositiveInt(argv[2], requested) ||
            !isSupportedBlockSize(requested)) {
            std::cerr << "Error: BLOCK_SIZE must be one of 2, 4, 8, 16, 32.\n";
            return false;
        }

        blockSize = requested;
    }

    return true;
}

/**
 * @brief Предел N для CPU-замера с учётом LAB_CPU_MAX_N.
 * @return Максимальный N; 0 — CPU-замер отключён.
 * @throws std::invalid_argument при некорректном значении переменной.
 */
int cpuBaselineMaxN() {
    const char* text = std::getenv("LAB_CPU_MAX_N");
    if (text == nullptr || *text == '\0') {
        return DEFAULT_CPU_BASELINE_MAX_N;
    }
    if (std::string_view(text) == "0") {
        return 0;
    }
    int value = 0;
    if (!parsePositiveInt(text, value)) {
        throw std::invalid_argument(
            std::string("LAB_CPU_MAX_N must be a non-negative integer, got ") + text);
    }
    return value;
}

/**
 * @brief Печатает значение метрики или N/A.
 * @param label Подпись перед значением.
 * @param value Значение метрики (<= 0 считается неопределённым).
 * @param unit Единица измерения, добавляемая к значению.
 */
void printMetric(const char* label, double value, const char* unit) {
    std::cout << label;
    if (value > 0.0) {
        std::cout << value << unit;
    } else {
        std::cout << "N/A";
    }
}

/**
 * @brief Выполняет прогрев и измерения одного случая.
 *
 * @details NUM_WARMUP прогревочных запусков не включаются в статистику;
 *          далее NUM_REPEATS измерений, по которым считаются медианы
 *          стадий и минимум Total. Корректность проверяется после
 *          последнего измерительного запуска: полным сравнением
 *          с CPU-эталоном (если он есть) либо verifySampled.
 *          Ошибка не прерывает программу, а записывается в result.status
 *          (OUT_OF_MEMORY / ERROR / VERIFY_FAILED).
 *
 * @param algorithm Алгоритм умножения.
 * @param strategy Стратегия памяти.
 * @param A Входная матрица A.
 * @param B Входная матрица B.
 * @param[out] C Буфер результата (обнуляется перед каждым запуском).
 * @param reference CPU-эталон; пустой — использовать verifySampled.
 * @param N Размер матриц.
 * @param[out] result Заполняемая структура результата.
 * @return false, если после ошибки GPU-контекст непригоден для работы.
 */
bool measureCase(
    Algorithm algorithm,
    MemoryStrategy strategy,
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    std::vector<BASE_TYPE>& C,
    const std::vector<BASE_TYPE>& reference,
    int N,
    BenchmarkResult& result
) {
    try {
        std::vector<double> h2d, kernel, d2h, total;

        // Прогревочные запуски не включаются в статистику.
        for (int repeat = 0; repeat < NUM_WARMUP + NUM_REPEATS; ++repeat) {
            std::fill(C.begin(), C.end(), BASE_TYPE{0});

            const Timing current =
                runOneCase(algorithm, strategy, A, B, C, N);

            if (repeat < NUM_WARMUP) {
                continue;
            }
            h2d.push_back(current.h2d);
            kernel.push_back(current.kernel);
            d2h.push_back(current.d2h);
            total.push_back(current.total);
        }

        result.h2dMedian = median(h2d);
        result.kernelMedian = median(kernel);
        result.d2hMedian = median(d2h);
        result.totalMedian = median(total);
        result.totalMin = minimum(total);

        // Проверка результата после последнего измерительного запуска.
        result.verified = reference.empty()
            ? verifySampled(C, A, B, N)
            : verifyResult(C, reference, N);
        result.status = result.verified ? "OK" : "VERIFY_FAILED";
        return true;
    }
    catch (const CudaError& error) {
        result.status = error.outOfMemory() ? "OUT_OF_MEMORY" : "ERROR";
        result.error = error.what();
    }
    catch (const std::bad_alloc&) {
        result.status = "OUT_OF_MEMORY";
        result.error = "Host memory allocation failed";
    }
    catch (const std::exception& error) {
        result.status = "ERROR";
        result.error = error.what();
    }

    // Сбрасываем "липкую" ошибку и проверяем, жив ли контекст. После
    // таймаута ядра (TDR) или обращения по неверному адресу он не восстановим.
    cudaGetLastError();
    return cudaDeviceSynchronize() == cudaSuccess;
}

} // namespace

/**
 * @brief Точка входа лабораторной работы №3.
 *
 * @details Выполняет серию экспериментов по сравнению алгоритмов
 *          умножения квадратных матриц и стратегий передачи данных
 *          между оперативной памятью CPU и памятью GPU.
 *
 *          Поддерживает полный бенчмарк и одиночный запуск с заданным N.
 *
 *          Для каждого размера матриц:
 *          1. Создаёт и инициализирует входные матрицы A и B.
 *          2. Вычисляет эталонный результат на CPU для небольших матриц.
 *          3. Выполняет прогревочные и измерительные запуски алгоритмов.
 *          4. Проверяет вычисленный результат.
 *          5. Вычисляет медианное и минимальное время выполнения.
 *          6. Сохраняет результаты экспериментов в CSV-файл.
 *
 *          Для N > 1024 полный CPU-эталон не вычисляется: используется
 *          verifySampled (выборочные элементы и полные строки на границах
 *          чанков стримов).
 *
 * @param argc Количество аргументов командной строки.
 * @param argv Аргументы командной строки.
 * @return 0 при успешном завершении; 1 при фатальной ошибке;
 *         2, если часть случаев не выполнена или не прошла проверку.
 */
int main(int argc, char** argv) try {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif

    if (argc == 2 && std::string_view(argv[1]) == "--list-sizes") {
        for (int size : MATRIX_SIZES) {
            std::cout << size << '\n';
        }
        return EXIT_SUCCESS;
    }

    std::vector<int> matrixSizes;
    bool singleRun = false;
    int blockSize = TILE_SIZE;

    if (!parseArguments(argc, argv, matrixSizes, singleRun, blockSize)) {
        return (argc == 2 &&
                (std::string_view(argv[1]) == "--help" ||
                 std::string_view(argv[1]) == "-h"))
            ? EXIT_SUCCESS
            : EXIT_FATAL;
    }
    setBlockSize(blockSize);
    const int cpuMaxN = cpuBaselineMaxN();
    std::srand(42);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << (singleRun ? "\n[SINGLE-RUN MODE]\n"
                            : "\n[FULL BENCHMARK MODE]\n");

    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::cerr << "Fatal: no CUDA devices found\n";
        return EXIT_FATAL;
    }

    printGPUInfo();
    const GPUInfo gpuInfo = getGPUInfo();
    const bool isFloat = std::is_same_v<BASE_TYPE, float>;
    const double gpuPeak = isFloat ? gpuInfo.gpu.peakFP32TFLOPS
                                   : gpuInfo.gpu.peakFP64TFLOPS;

    // if (gpuInfo.cpu.pCore.cpuId < 0 ||
    //     gpuInfo.cpu.pCore.peakFP32GFLOPS <= 0.0 ||
    //     gpuInfo.cpu.pCore.peakFP64GFLOPS <= 0.0) {
    //     std::cerr
    //         << "Fatal: P-core CPU peak is unavailable. "
    //         << "Check CPU topology and LAB_CPU_PCORE_* settings.\n";
    //     return EXIT_FATAL;
    // }
    const bool cpuPcorePeakAvailable =
        gpuInfo.cpu.pCore.cpuId >= 0 &&
        gpuInfo.cpu.pCore.peakFP32GFLOPS > 0.0 &&
        gpuInfo.cpu.pCore.peakFP64GFLOPS > 0.0;

    if (!cpuPcorePeakAvailable) {
        std::cerr
            << "Warning: P-core CPU peak is unavailable. "
            << "CPU theoretical peak metrics will be reported as N/A.\n";
    }

    std::cout << "========== THEORETICAL PEAK (" << kPrecisionName << ") ==========\n"
              << "CUDA devices visible: " << deviceCount << " (used: 1)\n"
              << "GPU: 2 x " << gpuInfo.gpu.clockMHz << " MHz x "
              << gpuInfo.gpu.smCount << " SM x "
              << (isFloat ? gpuInfo.gpu.fp32PerSM : gpuInfo.gpu.fp64PerSM)
              << " cores/SM";
    printMetric(" = ", gpuPeak, " TFLOPS\n");
    if (!(gpuPeak > 0.0)) {
        std::cout << " (unknown architecture: set LAB_GPU_FP32_PER_SM / "
                     "LAB_GPU_FP64_PER_SM)\n";
    }
    const auto printCpuCore = [](const char* name,
                                const CpuCorePeak& core) {
        std::cout << name << ":\n";

        std::cout << "  CPU id: " << core.cpuId << '\n';
        std::cout << "  Physical cores: " << core.coreCount << '\n';
        std::cout << "  Reported clock: " << core.clockGHz
          << " GHz (" << core.clockSource << ")\n";

        std::cout << "  FP32: "
                << core.fp32FlopsPerCycle << " FLOP/cycle";
        printMetric(" -> ", core.peakFP32GFLOPS, " GFLOPS per core\n");

        std::cout << "  FP64: "
                << core.fp64FlopsPerCycle << " FLOP/cycle";
        printMetric(" -> ", core.peakFP64GFLOPS, " GFLOPS per core\n");

        printMetric("  Aggregate FP32: ",
                    core.aggregateFP32GFLOPS, " GFLOPS\n");

        printMetric("  Aggregate FP64: ",
                    core.aggregateFP64GFLOPS, " GFLOPS\n");
    };

    std::cout << "\nCPU theoretical peak:\n";

#ifdef _WIN32

    // Windows: однородная топология CPU.
    if (cpuPcorePeakAvailable) {
        printCpuCore("CPU cores", gpuInfo.cpu.pCore);
    } else {
        std::cout << "CPU cores: N/A (topology not detected)\n";
    }

#elif defined(__linux__)

    // Linux: раздельное отображение P-core и E-core.
    if (cpuPcorePeakAvailable) {
        printCpuCore("P-cores", gpuInfo.cpu.pCore);
    } else {
        std::cout << "P-cores: N/A (topology not detected)\n";
    }

    if (gpuInfo.cpu.eCore.cpuId >= 0) {
        printCpuCore("E-cores", gpuInfo.cpu.eCore);
    } else {
        std::cout << "E-cores: N/A (topology not detected)\n";
    }

#endif

#ifdef _WIN32
    // Однородная топология Windows CPU: E-cores не предусмотрены.
#elif defined(__linux__)
    if (!gpuInfo.cpu.hybridTopologyDetected) {
        std::cout
            << "  Warning: hybrid CPU topology was not detected; "
            << "E-core peak is unavailable.\n";
    }
#endif
    std::cout << "\n\nBlock size: " << getBlockSize() << " x " << getBlockSize() << '\n';

    // Алгоритмы умножения матриц, участвующие в сравнении.
    const std::vector<Algorithm> algorithms = {
        Algorithm::Naive,
        Algorithm::StaticTiled,
        Algorithm::DynamicTiled,
        Algorithm::cuBLAS
    };

    // Базовые стратегии размещения памяти и потоковой передачи данных.
    std::vector<MemoryStrategy> strategies = {
        MemoryStrategy::Pageable,
        MemoryStrategy::Pinned,
        MemoryStrategy::PageableStreams,
        MemoryStrategy::PinnedStreams
    };

    // Unified Memory включается с учётом платформы и возможностей GPU.
#ifdef __linux__
    if (isUnifiedPrefetchSupported()) {
        strategies.push_back(MemoryStrategy::UnifiedPrefetch);
    } else {
        std::cout
            << "Skipping Unified Prefetch: "
            << "GPU does not support concurrent managed access.\n";
    }
    strategies.push_back(MemoryStrategy::UnifiedManaged);
#elif defined(_WIN32)
    strategies.push_back(MemoryStrategy::UnifiedManaged);

    std::cout
        << "Note: Windows Unified Memory has limited support "
        << "(concurrentManagedAccess = 0). "
        << "Performance may be significantly lower.\n";
#endif

    // Раздельные файлы для полного и одиночного режимов.
    const std::string csvFileName =
        std::string(singleRun ? "cuda_lab3_single" : "cuda_lab3") +
        (isFloat ? "_f32" : "_f64") +
        "_b" + std::to_string(getBlockSize()) +
        (singleRun ? "_N" + std::to_string(matrixSizes.front()) : "") +
        ".csv";

    std::ofstream csv(csvFileName, std::ios::out | std::ios::trunc);

    if (!csv.is_open()) {
        std::cerr << "Cannot open CSV file: " << csvFileName << '\n';
        return EXIT_FATAL;
    }

    writeCSVHeader(csv);

    int failedCases = 0;

    for (int N : matrixSizes) {
        std::cout << "\n====================================\n";
        std::cout << "MATRIX SIZE: " << N << " x " << N << '\n';
        std::cout << "====================================\n";

        // Pinned-буферы освобождаются при любом выходе из итерации
        // (до выделения матриц следующего N и до уничтожения CUDA-контекста).
        struct PinnedRelease {
            ~PinnedRelease() { releasePinnedHost(); }
        } pinnedRelease;

        // Ошибка подготовки одного размера не отменяет остальные.
        std::vector<BASE_TYPE> A, B, C, C_reference;
        double cpuBaselineMs = 0.0;

        try {
            const std::size_t matrixElements =
                static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
            A.resize(matrixElements);
            B.resize(matrixElements);
            C.resize(matrixElements);

            initMatrix(A, N);
            initMatrix(B, N);

            // Полный CPU-эталон вычисляется только для небольших матриц.
            if (N <= 1024) {
                std::cout << "Computing CPU reference...\n";
                computeCPU(A, B, C_reference, N);
            } else {
                std::cout
                    << "CPU full reference skipped (N > 1024).\n"
                    << "Independent sampled CPU verification will be used.\n";
            }

            if (N <= cpuMaxN) {
                std::cout << "\nBenchmarking CPU baseline...\n";
                std::vector<BASE_TYPE> C_cpu;
                cpuBaselineMs = benchmarkCPU(A, B, C_cpu, N, gpuInfo.cpu.pCore.cpuId);
                std::cout << "CPU baseline: " << cpuBaselineMs << " ms\n";
            } else {
                std::cout << "CPU baseline skipped (N > " << cpuMaxN
                          << ", see LAB_CPU_MAX_N).\n";
            }
        }
        catch (const std::bad_alloc&) {
            std::cerr << "Error: not enough host memory for N = " << N
                      << ", size skipped\n";
            ++failedCases;
            continue;
        }

        // Pinned host-буферы: разовая подготовка вне замеров (как и
        // заполнение std::vector для Pageable). При неудаче стратегии
        // Pinned / Pinned Streams получат статус ERROR, остальные выполнятся.
        try {
            const double pinnedPrepMs = preparePinnedHost(A, B, N);
            std::cout << "Pinned host buffers (3 x N^2, one-time "
                      << "cudaMallocHost + fill): " << pinnedPrepMs << " ms\n";
        }
        catch (const std::exception& error) {
            std::cerr << "Warning: cannot prepare pinned host buffers for N = "
                      << N << ": " << error.what() << '\n';
            releasePinnedHost();
            cudaGetLastError();
        }

        // Для SpeedupPageable нужны результаты всех стратегий одного N.
        std::vector<BenchmarkResult> allResults;

        for (MemoryStrategy strategy : strategies) {
            std::cout << "\nMemory strategy: "
                      << strategyName(strategy) << '\n';

            std::vector<BenchmarkResult> strategyResults;
            bool contextAlive = true;

            for (Algorithm algorithm : algorithms) {
                if (algorithm == Algorithm::cuBLAS && blockSize != TILE_SIZE) {
                    std::cout
                        << "  Algorithm: cuBLAS ... SKIPPED "
                        << "(block-size independent; measured at TILE_SIZE = "
                        << TILE_SIZE << ")\n";
                    continue;
                }
                std::cout << "  Algorithm: " << algorithmName(algorithm)
                          << " ... " << std::flush;

                BenchmarkResult result;
                result.N = N;
                result.blockSize = algorithm == Algorithm::cuBLAS ? 0 : getBlockSize();
                result.precision = kPrecisionName;
                result.strategy = strategyName(strategy);
                result.algorithm = algorithmName(algorithm);
                result.cpuMs = cpuBaselineMs;

                // Решётка блоков; cuBLAS выбирает конфигурацию сам.
                if (algorithm != Algorithm::cuBLAS) {
                    const bool streaming =
                        strategy == MemoryStrategy::PageableStreams ||
                        strategy == MemoryStrategy::PinnedStreams;
                    const int parts = streaming ? std::min(NUM_STREAMS, N) : 1;
                    const int rows = (N + parts - 1) / parts;
                    result.gridX = (N + blockSize - 1) / blockSize;
                    result.gridY = (rows + blockSize - 1) / blockSize;
                }

                contextAlive = measureCase(
                    algorithm, strategy, A, B, C, C_reference, N, result);

                if (result.status == "OK" || result.status == "VERIFY_FAILED") {
                    std::cout
                        << (result.verified ? "OK" : "FAILED")
                        << " | H2D: " << result.h2dMedian
                        << " ms | Kernel: " << result.kernelMedian
                        << " ms | D2H: " << result.d2hMedian
                        << " ms | Total: " << result.totalMedian
                        << " ms\n";
                } else {
                    std::cout << result.status << '\n';
                    std::cerr << "    " << result.error << '\n';
                }
                if (result.status != "OK") {
                    ++failedCases;
                }

                strategyResults.push_back(result);
                if (!contextAlive) {
                    break;
                }
            }

            allResults.insert(
                allResults.end(), strategyResults.begin(), strategyResults.end());

            if (!contextAlive) {
                // Сохраняем уже завершённые случаи текущего N, даже если
                // CUDA-контекст стал непригоден до окончания всех стратегий.
                calculateBenchmarkMetrics(allResults, gpuInfo);
                for (const BenchmarkResult& partialResult : allResults) {
                    writeCSVRow(csv, partialResult, gpuInfo);
                }
                std::cerr << "Fatal: GPU context is no longer usable. "
                             "Partial results saved to " << csvFileName << '\n';
                return EXIT_FATAL;
            }
        }

        // Теперь доступны и строки Pageable, и строки остальных стратегий.
        calculateBenchmarkMetrics(allResults, gpuInfo);

        for (const BenchmarkResult& result : allResults) {
            writeCSVRow(csv, result, gpuInfo);

            std::cout << "\n  [" << result.strategy << " | "
                      << result.algorithm << "] " << result.status << '\n';
            printMetric("    Kernel: ", result.gflopsKernel, " GFLOPS");
            printMetric(" | of GPU peak: ", result.peakUtilizationKernelPct, "%");
            printMetric("\n    Total: ", result.gflopsTotal, " GFLOPS");
            printMetric(" | of GPU peak: ", result.peakUtilizationTotalPct, "%");
            printMetric("\n    CPU: ", result.cpuGflops, " GFLOPS");
#ifdef _WIN32
            printMetric(" | of 1 CPU core peak: ",
                        result.cpuPcorePeakUtilizationPct, "%");
#else
            printMetric(" | of 1 P-core peak: ",
                        result.cpuPcorePeakUtilizationPct, "%");
#endif
            printMetric("\n    CPU speedup (Kernel): ", result.speedupCPUKernel, "x");
            printMetric(" | (Total): ", result.speedupCPUTotal, "x");
            printMetric("\n    Naive speedup (Kernel): ", result.speedupNaiveKernel, "x");
            printMetric(" | (Total): ", result.speedupNaiveTotal, "x");
            printMetric("\n    Pageable speedup (Kernel): ", result.speedupPageableKernel, "x");
            printMetric(" | (Total): ", result.speedupPageableTotal, "x");
            std::cout << '\n';
        }
    }

    csv.close();
    if (csv.fail()) {
        std::cerr << "Error: cannot finalize " << csvFileName << '\n';
        return EXIT_FATAL;
    }

    std::cout << "\n====================================\n";
    std::cout << "BENCHMARK FINISHED\n";
    std::cout << "Results saved to " << csvFileName << '\n';
    if (failedCases > 0) {
        std::cout << "Failed cases: " << failedCases
                  << " (see Status column)\n";
    }
    std::cout << "====================================\n";

    return failedCases == 0 ? EXIT_SUCCESS : EXIT_PARTIAL;
}
catch (const std::exception& error) {
    std::cerr << "Fatal: " << error.what() << '\n';
    return EXIT_FATAL;
}

