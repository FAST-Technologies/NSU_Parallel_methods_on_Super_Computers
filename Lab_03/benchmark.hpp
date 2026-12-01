
/**
 * @file benchmark.hpp
 * @brief Интерфейс подсистемы бенчмаркинга CUDA.
 *
 * @details Содержит перечисления алгоритмов и стратегий памяти,
 *          структуры результатов измерений, а также объявления
 *          функций для запуска экспериментов, обработки статистики
 *          и сохранения результатов в CSV-файл.
 * @author F.A.S.T. DEVELOPMENT aka Ямщиков Владимир, группа 26162.
 * @date 15.11.2026.
 * @version 2.0.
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
 *          Для потоковых стратегий H2D и D2H - максимальные длительности
 *          передач среди CUDA streams, Kernel - объединение интервалов
 *          выполнения ядер. Это не последовательные составляющие Total.
 *
 *          Total измеряется отдельно и включает полную стоимость
 *          одного запуска: подготовку host-буферов, создание CUDA-ресурсов,
 *          выделение памяти, передачу данных, вычисления и освобождение
 *          ресурсов.
 *
 *          Для Unified Managed автоматическая миграция страниц может
 *          учитываться во времени Kernel и Total
 * Определения стадий:
 *  - H2D: всё, что переносит входные данные на GPU, без cudaMalloc.
 *    Unified Managed: заполнение managed-буферов на CPU (миграция страниц
 *    происходит внутри ядра и попадает в Kernel).
 *    Unified Prefetch: заполнение + явный prefetch на GPU.
 *  - Total: от начала подготовки host-буферов (в т.ч. pinned) до освобождения
 *    GPU-ресурсов. cuBLAS-handle создаётся один раз и в Total не входит.
 *  - D2H для Pageable/Pinned: только передача GPU -> CPU; копирование из
 *    pinned-буфера в std::vector входит в Total.
 *  - Kernel для потоковых стратегий может включать простои между участками,
 *    только если они перекрыты другим интервалом ядра.
 */
struct Timing {
    double h2d = 0.0;     ///< Время передачи данных с CPU на GPU.
    double kernel = 0.0;  ///< Время выполнения вычислений на GPU.
    double d2h = 0.0;     ///< Время получения результата с GPU на CPU.
    double total = 0.0;   ///< Полное измеренное время одного запуска.
};

/**
 * @brief Характеристики CUDA-устройства и теоретические пики.
 */
struct GPUInfo {
    std::string name;
    std::string cudaVersion;
    GpuPeak gpu;
    CpuPeak cpu;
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
    int N = 0; ///< Размер квадратных матриц N x N.
    int blockSize = 0; ///< Размер стороны CUDA-блока (тайла).
    int threadsPerBlock = 0;
    int gridX = 0;              ///< Решётка блоков по X (0 для cuBLAS).
    int gridY = 0;              ///< Решётка блоков по Y (для streams - на один chunk).

    std::string precision; ///< "f32" или "f64".
    std::string strategy; ///< Название стратегии управления памятью.
    std::string algorithm; ///< Название вычислительного алгоритма.

    std::string status = "OK";  ///< OK, VERIFY_FAILED, OUT_OF_MEMORY, ERROR.
    std::string error;          ///< Текст ошибки.
    bool verified = false; ///< Результат проверки корректности вычислений.

    std::string gpuName;
    std::string cudaVersion;

    // CPU baseline.
    double cpuMs = 0.0;

    // Исходные времена GPU.
    double h2dMedian = 0.0; ///< Медианное время передачи H2D, мс.
    double kernelMedian = 0.0; ///< Медианное время выполнения ядра, мс.
    double d2hMedian = 0.0; ///< Медианное время передачи D2H, мс.
    double totalMedian = 0.0; ///< Медианное полное время выполнения, мс.
    double totalMin = 0.0; ///< Минимальное полное время выполнения, мс.

    // Объём вычислений: 2 * N^3.
    double flopCount = 0.0;

    // CPU: достигнутая производительность и доля пика одного P-core.
    double cpuGflops = 0.0;
    double cpuPcorePeakUtilizationPct = 0.0;
    
    // Speedup относительно Naive.
    double speedupNaiveKernel = 0.0;
    double speedupNaiveTotal = 0.0;

    // Speedup относительно стратегии Pageable.
    double speedupPageableKernel = 0.0;
    double speedupPageableTotal = 0.0;

    // Speedup относительно CPU.
    double speedupCPUKernel = 0.0;
    double speedupCPUTotal = 0.0;

    // Пропускная способность копирования (только Pageable и Pinned).
    double h2dGBps = 0.0;
    double d2hGBps = 0.0;

    // // Производительность.
    // double equivalentGflopsH2D = 0.0;
    // double gflopsKernel = 0.0; ///< 2*N^3 / медианное время ядра, GFLOPS.
    // double equivalentGflopsD2H = 0.0;
    // double gflopsTotal = 0.0; ///< 2*N^3 / медианное полное время, GFLOPS.

    // Производительность GPU.
    double gflopsKernel = 0.0; ///< 2*N^3 / медианное время ядра, GFLOPS.
    double gflopsTotal = 0.0; ///< 2*N^3 / медианное полное время, GFLOPS.
    double tflopsKernel = 0.0;
    double tflopsTotal = 0.0;

    // Доля теоретического пика GPU.
    double peakUtilizationKernelPct = 0.0;
    double peakUtilizationTotalPct = 0.0;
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
 */
void printGPUInfo();

/**
 * @brief Получает основные характеристики текущего GPU.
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
 * Вычисления выполняются с типом BASE_TYPE.
 * Возвращает медианное время измерительных запусков.
 */
double benchmarkCPU(
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    std::vector<BASE_TYPE>& C,
    int N,
    int cpuId
);

/**
 * @brief Рассчитывает производные метрики для результатов эксперимента.
 *
 * Сопоставляет алгоритмы с Naive в пределах одинаковых
 * N, Block, Precision и Strategy, а стратегии памяти — с Pageable
 * в пределах одинаковых N, Block, Precision и Algorithm.
 * В results должны находиться результаты всех стратегий для одного N.
 */
void calculateBenchmarkMetrics(
    std::vector<BenchmarkResult>& results,
    const GPUInfo& gpuInfo
);

/**
 * @brief Записывает заголовок CSV-файла с результатами экспериментов.
 * @param file Открытый поток выходного CSV-файла.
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
 * @param values Набор значений для обработки.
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
 */
bool isSupportedBlockSize(int blockSize);

/**
 * @brief Задаёт размер CUDA-блока.
 */
void setBlockSize(int blockSize);

/**
 * @brief Возвращает текущий размер CUDA-блока.
 */
int getBlockSize();

/**
 * @brief Записывает строку CSV с экранированием специальных символов.
 */
void writeCSVString(std::ofstream& file, const std::string& value);

/**
 * @brief Записывает числовое поле CSV.
 *
 * Нулевые, отрицательные и некорректные значения
 * выводятся пустым полем.
 */
void writeCSVNumber(std::ofstream& file, double value);

/**
 * @brief Рассчитывает производные метрики всех алгоритмов.
 *
 * SpeedupNaive сравнивает алгоритмы при одинаковых N, Block, Precision
 * и Strategy. SpeedupPageable сравнивает стратегии при одинаковых N,
 * Block, Precision и Algorithm.
 * Недостоверные результаты и невалидные базовые времена не участвуют
 * в сравнении. Для расчёта SpeedupPageable results должны содержать
 * все стратегии памяти для одного N.
 *
 * @param results Результаты всех алгоритмов одной конфигурации.
 * @param gpuInfo Характеристики GPU.
 */
void calculateBenchmarkMetrics(
    std::vector<BenchmarkResult>& results,
    const GPUInfo& gpuInfo
);