/**
 * @file benchmark.hpp
 * @brief Интерфейс подсистемы бенчмаркинга CUDA.
 *
 * @details Содержит перечисления алгоритмов и стратегий памяти,
 *          структуры результатов измерений, а также объявления
 *          функций для запуска экспериментов, обработки статистики
 *          и сохранения результатов в CSV-файл.
 *
 * @author F.A.S.T. DEVELOPMENT aka Ямщиков Владимир, группа 26162.
 * @date 02.12.2026.
 * @version 3.1.
 */

#pragma once

#include "config.hpp"
#include "peak.hpp"
#include "cuda_utils.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <chrono>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

/**
 * @brief Вычислительный алгоритм умножения матриц.
 */
enum class Algorithm {
    Naive,         ///< Наивное умножение с использованием глобальной памяти.
    StaticTiled,   ///< Блочное умножение со статической shared memory.
    DynamicTiled,  ///< Блочное умножение с динамической shared memory.
    cuBLAS         ///< Умножение с использованием библиотеки NVIDIA cuBLAS.
};

/**
 * @brief Стратегия размещения и передачи данных между CPU и GPU.
 */
enum class MemoryStrategy {
    Pageable,         ///< Обычная страничная память CPU и полная передача матриц.
    Pinned,           ///< Закреплённая страничная память CPU и полная передача матриц.
    PageableStreams,  ///< Обычная память CPU и передача частей матриц через CUDA streams.
    PinnedStreams,    ///< Закреплённая память CPU и передача частей матриц через CUDA streams.
    UnifiedPrefetch,  ///< Unified Memory с явным предварительным перемещением данных.
    UnifiedManaged    ///< Unified Memory с автоматической миграцией страниц.
};

/**
 * @brief Временные характеристики одного запуска бенчмарка.
 *
 * @details Все значения времени представлены в миллисекундах.
 *
 *          Определения стадий:
 *          - **H2D** — всё, что переносит входные данные на GPU, без
 *            cudaMalloc. Unified Managed: заполнение managed-буферов на CPU
 *            (миграция страниц происходит внутри ядра и попадает в Kernel).
 *            Unified Prefetch: заполнение + явный prefetch на GPU.
 *          - **Kernel** — время выполнения вычислений на GPU. Для потоковых
 *            стратегий — объединение интервалов выполнения ядер: простои
 *            между участками учитываются, только если они перекрыты другим
 *            интервалом ядра. Для Unified Managed может включать
 *            автоматическую миграцию страниц.
 *          - **D2H** — получение результата на CPU: только передача
 *            GPU -> CPU.
 *          - **Total** — от создания CUDA-ресурсов (streams, события,
 *            device/managed-буферы) до их освобождения: выделение
 *            device-памяти, передачи, вычисления, освобождение.
 *            Host-буферы (std::vector для Pageable, pinned-буферы для
 *            Pinned — см. preparePinnedHost) готовятся заранее и в Total
 *            не входят. cuBLAS-handle создаётся один раз и в Total не входит.
 *
 * @note Для потоковых стратегий H2D, Kernel и D2H — объединения интервалов
 *       соответствующих операций всех streams в общей шкале (H2D
 *       дополнительно включает передачу B). Стадии перекрываются, поэтому
 *       их сумма может превышать Total — складывать их для сверки
 *       с Total некорректно.
 */
struct Timing {
    double h2d = 0.0;     ///< Время передачи данных с CPU на GPU, мс.
    double kernel = 0.0;  ///< Время выполнения вычислений на GPU, мс.
    double d2h = 0.0;     ///< Время получения результата с GPU на CPU, мс.
    double total = 0.0;   ///< Полное измеренное время одного запуска, мс.
};

/**
 * @brief Характеристики CUDA-устройства и теоретические пики CPU/GPU.
 */
struct GPUInfo {
    std::string name;        ///< Название GPU из cudaDeviceProp.
    std::string cudaVersion; ///< Версия CUDA Runtime ("major.minor").
    peak::GpuPeak gpu;       ///< Пиковая производительность GPU.
    peak::CpuPeak cpu;       ///< Пиковая производительность CPU.
};

/**
 * @brief Итоговые статистические данные одного эксперимента.
 *
 * @details Содержит размер матриц, названия использованного алгоритма
 *          и стратегии памяти, медианные значения времени выполнения,
 *          минимальное полное время и результат проверки корректности.
 *          Нулевое значение числового поля означает "не определено"
 *          и записывается в CSV пустым полем.
 */
struct BenchmarkResult {
    int N = 0;                  ///< Размер квадратных матриц N x N.
    int blockSize = 0;          ///< Размер стороны CUDA-блока (тайла); 0 для cuBLAS.
    int threadsPerBlock = 0;    ///< Потоков в блоке: blockSize^2.
    int gridX = 0;              ///< Решётка блоков по X (0 для cuBLAS).
    int gridY = 0;              ///< Решётка блоков по Y (для streams — на один chunk).

    std::string precision; ///< "f32" или "f64".
    std::string strategy;  ///< Название стратегии управления памятью.
    std::string algorithm; ///< Название вычислительного алгоритма.

    std::string status = "OK";  ///< OK, VERIFY_FAILED, OUT_OF_MEMORY, ERROR.
    std::string error;          ///< Текст ошибки.
    bool verified = false;      ///< Результат проверки корректности вычислений.

    std::string gpuName;     ///< Название GPU (дублируется в CSV из GPUInfo).
    std::string cudaVersion; ///< Версия CUDA Runtime.

    /// Медианное время однопоточного CPU-умножения, мс (0 — не измерялось).
    double cpuMs = 0.0;

    /// Исходные времена GPU (медианы измерительных запусков).
    double h2dMedian = 0.0;    ///< Медианное время передачи H2D, мс.
    double kernelMedian = 0.0; ///< Медианное время выполнения ядра, мс.
    double d2hMedian = 0.0;    ///< Медианное время передачи D2H, мс.
    double totalMedian = 0.0;  ///< Медианное полное время выполнения, мс.
    double totalMin = 0.0;     ///< Минимальное полное время выполнения, мс.

    /// Объём вычислений: 2 * N^3 (умножение + сложение на каждый элемент).
    double flopCount = 0.0;

    /// CPU: достигнутая производительность и доля пика одного P-core.
    double cpuGflops = 0.0;                 ///< 2*N^3 / cpuMs, GFLOPS.
    double cpuPcorePeakUtilizationPct = 0.0; ///< Доля пика одного P-core, %.

    /// Speedup относительно Naive (та же конфигурация N/Block/Precision/Strategy).
    double speedupNaiveKernel = 0.0; ///< По времени ядра.
    double speedupNaiveTotal = 0.0;  ///< По полному времени.

    /// Speedup относительно стратегии Pageable (та же конфигурация N/Block/Precision/Algorithm).
    double speedupPageableKernel = 0.0; ///< По времени ядра.
    double speedupPageableTotal = 0.0;  ///< По полному времени.

    /// Speedup относительно CPU.
    double speedupCPUKernel = 0.0; ///< cpuMs / kernelMedian.
    double speedupCPUTotal = 0.0;  ///< cpuMs / totalMedian.

    /// Пропускная способность копирования, ГБ/с (только Pageable и Pinned).
    double h2dGBps = 0.0; ///< H2D: передаются A и B (2 матрицы).
    double d2hGBps = 0.0; ///< D2H: передаётся C (1 матрица).

    /// Производительность GPU.
    double gflopsKernel = 0.0; ///< 2*N^3 / медианное время ядра, GFLOPS.
    double gflopsTotal = 0.0;  ///< 2*N^3 / медианное полное время, GFLOPS.
    double tflopsKernel = 0.0; ///< То же в TFLOPS.
    double tflopsTotal = 0.0;  ///< То же в TFLOPS.

    /// Доля теоретического пика GPU, %.
    double peakUtilizationKernelPct = 0.0; ///< По времени ядра.
    double peakUtilizationTotalPct = 0.0;  ///< По полному времени.
};

/**
 * @brief Внутренние типы и функции реализации бенчмарка.
 *
 * @details Не являются частью публичного API. Объявлены здесь, чтобы
 *          интерфейс и документация внутренних компонентов находились
 *          в одном месте, а реализации оставались в benchmark.cu.
 */
namespace detail {

/** @brief Монотонные часы для измерений на стороне CPU. */
using Clock = std::chrono::steady_clock;

/** @brief Текущий размер блока; по умолчанию берётся из config.hpp. */
extern int g_blockSize;

/**
 * @brief Возвращает текстовое представление статуса cuBLAS.
 *
 * Используется при выводе диагностических сообщений
 * в случае ошибки вызова библиотеки cuBLAS.
 *
 * @param status Код состояния cuBLAS.
 * @return Строковое имя соответствующего статуса.
 */
const char* cublasStatusName(cublasStatus_t status);

/**
 * @brief Проверяет, является ли время (или метрика) допустимым значением.
 */
bool isValidTime(double value);

/** @brief Проверяет, относится ли точность к FP64. */
bool isDoublePrecision(const std::string& precision);

/**
 * @brief Вычисляет продолжительность интервала времени в миллисекундах.
 *
 * Использует монотонные часы std::chrono::steady_clock.
 *
 * @param start Начальная временная отметка.
 * @param end Конечная временная отметка.
 * @return Продолжительность интервала в миллисекундах.
 */
double elapsedMilliseconds(Clock::time_point start, Clock::time_point end);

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
double eventElapsed(cudaEvent_t start, cudaEvent_t stop);

/**
 * @brief Разделяемый cuBLAS-handle: создаётся один раз, чтобы cublasCreate
 *        и ленивая инициализация не попадали в каждое измерение.
 *
 * @return Дескриптор cuBLAS с временем жизни до завершения программы.
 * @note Разрушается статическим деструктором при выходе из программы.
 */
cublasHandle_t sharedHandle();

/**
 * @brief Пул handle'ов, по одному на CUDA stream (создаётся один раз).
 *
 * @param count Требуемое количество handle'ов.
 * @return Вектор дескрипторов; при повторных вызовах только дополняется.
 *
 * @note Отдельный handle на stream позволяет привязать cuBLAS к потоку
 *       через cublasSetStream без гонок между потоками выполнения.
 */
std::vector<cublasHandle_t>& streamHandlePool(int count);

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
cudaError_t prefetchManaged(const void* ptr, std::size_t bytes, bool toCpu);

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
    int N = 0;                       ///< Размер, для которого подготовлены буферы; 0 — нет.
    const BASE_TYPE* srcA = nullptr; ///< Источник A (для контроля соответствия).
    const BASE_TYPE* srcB = nullptr; ///< Источник B (для контроля соответствия).
};

/** @brief Единственный набор pinned-буферов текущего N. */
PinnedHostSet& pinnedHost();

/**
 * @brief Возвращает pinned-буферы, подготовленные для этих A, B и N.
 * @throws std::logic_error если preparePinnedHost() не вызывалась для них.
 */
PinnedHostSet& requirePinnedHost(
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    int N
);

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
    cublasHandle_t handle = nullptr
);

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

    ~DrainGuard();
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
    int N
);

/**
 * @brief Суммарная длина объединения интервалов (перекрытия считаются раз).
 *
 * @param intervals Пары (начало, конец) в общей шкале времени, мс.
 * @return Длина объединения; вырожденные интервалы (end <= begin) игнорируются.
 */
double unionLength(std::vector<std::pair<double, double>> intervals);

/** @brief Вычисляет длину временного диапазона, охватывающего все интервалы. */
double spanLength(
    const std::vector<std::pair<double, double>>& intervals
);

/** @brief Набор CUDA-событий для одного stream для измерения стадий. */
struct StreamEvents {
    CudaEvent h2dStart, h2dStop;        ///< Границы передачи чанка A (H2D).
    CudaEvent kernelStart, kernelStop;  ///< Границы участка ядра.
    CudaEvent d2hStart, d2hStop;        ///< Границы передачи чанка C (D2H).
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
    int N
);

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
    explicit CpuAffinityGuard(int cpuId);

    CpuAffinityGuard(const CpuAffinityGuard&) = delete;
    CpuAffinityGuard& operator=(const CpuAffinityGuard&) = delete;

    /** @brief Восстанавливает исходную маску affinity (без исключений). */
    ~CpuAffinityGuard();

private:
    cpu_set_t oldMask_{}; ///< Исходная маска affinity для восстановления.
    bool active_ = false; ///< true, если привязка была успешно установлена.
};

#endif

} // namespace detail

/**
 * @brief Возвращает текстовое имя вычислительного алгоритма.
 * @param algorithm Выбранный алгоритм.
 * @return Строковое представление алгоритма.
 */
const char* algorithmName(Algorithm algorithm);

/**
 * @brief Возвращает текстовое имя стратегии управления памятью.
 * @param strategy Выбранная стратегия памяти.
 * @return Строковое представление стратегии.
 */
const char* strategyName(MemoryStrategy strategy);

/**
 * @brief Выводит информацию о текущем CUDA-устройстве.
 *
 * @details Выводит название GPU, Compute Capability, объём глобальной
 *          памяти, количество мультипроцессоров, максимальное число
 *          потоков в блоке и характеристики поддержки Unified Memory.
 *
 * @throws CudaError при ошибке получения свойств устройства.
 */
void printGPUInfo();

/**
 * @brief Получает основные характеристики текущего GPU.
 * @return Заполненная структура GPUInfo (устройство, версия CUDA, пики).
 * @throws CudaError при ошибке запросов CUDA Runtime.
 */
GPUInfo getGPUInfo();

/**
 * @brief Проверяет поддержку Unified Memory prefetch текущим GPU.
 *
 * @details Проверка выполняется по свойству concurrentManagedAccess
 *          текущего CUDA-устройства.
 *
 * @return true, если устройство поддерживает concurrent managed access;
 *         false в противном случае или при ошибке получения свойств.
 */
bool isUnifiedPrefetchSupported();

/**
 * @brief Выделяет pinned host-буферы под A, B, C и копирует в них A и B.
 *
 * @details Вызывается один раз на размер N до замеров стратегий Pinned
 *          и PinnedStreams. cudaMallocHost — дорогая разовая операция
 *          (закрепление страниц ОС), и в реальной программе pinned-буфер
 *          выделяется один раз и переиспользуется; поэтому её время
 *          в Total не входит, а возвращается отдельно для отчёта.
 *          Повторный вызов освобождает прежние буферы.
 *
 * @param A Входная матрица A (её data() запоминается для контроля).
 * @param B Входная матрица B.
 * @param N Размер стороны матриц.
 * @return Время выделения и заполнения pinned-буферов, мс.
 *
 * @throws CudaError при ошибке cudaMallocHost (в т.ч. нехватка памяти).
 * @throws std::invalid_argument при несоответствии размеров.
 */
double preparePinnedHost(
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    int N
);

/**
 * @brief Освобождает pinned host-буферы, выделенные preparePinnedHost().
 */
void releasePinnedHost() noexcept;

/**
 * @brief Выполняет один эксперимент с выбранным алгоритмом и стратегией памяти.
 *
 * @param algorithm Вычислительный алгоритм умножения матриц.
 * @param strategy Стратегия размещения и передачи данных.
 * @param A Входная матрица A размером N x N.
 * @param B Входная матрица B размером N x N.
 * @param[out] C Вектор для записи результирующей матрицы C размером N x N.
 * @param N Размер стороны квадратных матриц.
 *
 * @return Структура Timing с измеренными временными характеристиками.
 *
 * @throws std::invalid_argument при некорректном N или размерах буферов.
 * @throws CudaError при ошибке CUDA или cuBLAS.
 *
 * @note Для потоковых стратегий матрица B передаётся на GPU один раз,
 *       а вычисление выполняется над частями матриц A и C.
 */
Timing runOneCase(
    Algorithm algorithm,
    MemoryStrategy strategy,
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    std::vector<BASE_TYPE>& C,
    int N
);

/**
 * @brief Измеряет время последовательного CPU-умножения.
 *
 * @details Вычисления выполняются с накоплением в BASE_TYPE (в отличие
 *          от computeCPU, где эталон копится в double). На Linux поток
 *          закрепляется на указанном логическом CPU на время замера.
 *          Возвращает медиану NUM_REPEATS измерительных запусков
 *          после NUM_WARMUP прогревов.
 *
 * @param A Входная матрица A.
 * @param B Входная матрица B.
 * @param[out] C Вектор для результата.
 * @param N Размер стороны матриц.
 * @param cpuId Логический CPU для закрепления (Linux; иначе игнорируется).
 * @return Медианное время, мс; 0.0 при некорректных входных данных.
 */
double benchmarkCPU(
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    std::vector<BASE_TYPE>& C,
    int N,
    int cpuId
);

/**
 * @brief Рассчитывает производные метрики всех алгоритмов.
 *
 * @details GFLOPS = 2*N^3 / время; доля пика — относительно теоретического
 *          пика выбранной точности (см. peak.hpp). SpeedupNaive сравнивает
 *          алгоритмы при одинаковых N, Block, Precision и Strategy.
 *          SpeedupPageable сравнивает стратегии памяти при одинаковых N,
 *          Block, Precision и Algorithm. Недостоверные результаты
 *          (verified = false) и невалидные базовые времена не участвуют
 *          в сравнении. Для расчёта SpeedupPageable results должны
 *          содержать все стратегии памяти для одного N.
 *
 * @param[in,out] results Результаты всех алгоритмов одной конфигурации.
 * @param gpuInfo Характеристики устройства и теоретические пики.
 */
void calculateBenchmarkMetrics(
    std::vector<BenchmarkResult>& results,
    const GPUInfo& gpuInfo
);

/**
 * @brief Записывает заголовок CSV-файла с результатами экспериментов.
 * @param file Открытый поток выходного CSV-файла.
 * @throws std::runtime_error если запись не удалась.
 */
void writeCSVHeader(std::ofstream& file);

/**
 * @brief Записывает результаты одного эксперимента в CSV-файл.
 * @param file Открытый поток выходного CSV-файла.
 * @param result Структура с результатами эксперимента.
 * @param info Характеристики устройства.
 * @throws std::runtime_error если запись не удалась.
 */
void writeCSVRow(
    std::ofstream& file,
    const BenchmarkResult& result,
    const GPUInfo& info
);

/**
 * @brief Вычисляет медиану набора измерений.
 *
 * @param values Набор значений для обработки (копируется и сортируется).
 * @return Медиана отсортированного набора; 0.0, если набор пуст.
 *
 * @note Для чётного количества элементов возвращается среднее
 *       арифметическое двух центральных значений.
 */
double median(std::vector<double> values);

/**
 * @brief Возвращает минимальное значение набора измерений.
 *
 * @param values Набор значений для обработки.
 * @return Минимальное значение; 0.0, если набор пуст.
 */
double minimum(const std::vector<double>& values);

/**
 * @brief Проверяет допустимость размера CUDA-блока.
 * @param blockSize Проверяемый размер стороны блока.
 * @return true для значений 2, 4, 8, 16, 32.
 */
bool isSupportedBlockSize(int blockSize);

/**
 * @brief Задаёт размер CUDA-блока для последующих запусков.
 * @param blockSize Новый размер стороны блока.
 * @throws std::invalid_argument если размер не поддерживается.
 */
void setBlockSize(int blockSize);

/**
 * @brief Возвращает текущий размер CUDA-блока.
 * @return Действующий размер стороны блока.
 */
int getBlockSize();

/**
 * @brief Записывает строку CSV с экранированием специальных символов.
 *
 * @details Значение заключается в двойные кавычки; внутренние кавычки
 *          удваиваются, переводы строк заменяются пробелами.
 *
 * @param file Открытый поток выходного CSV-файла.
 * @param value Записываемая строка.
 */
void writeCSVString(std::ofstream& file, const std::string& value);

/**
 * @brief Записывает числовое поле CSV.
 *
 * @details Нулевые, отрицательные и некорректные (NaN/Inf) значения
 *          выводятся пустым полем — «не определено».
 *
 * @param file Открытый поток выходного CSV-файла.
 * @param value Записываемое значение.
 */
void writeCSVNumber(std::ofstream& file, double value);