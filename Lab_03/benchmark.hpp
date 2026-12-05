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

#include <fstream>
#include <string>
#include <vector>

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
    GpuPeak gpu;             ///< Пиковая производительность GPU.
    CpuPeak cpu;             ///< Пиковая производительность CPU.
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
