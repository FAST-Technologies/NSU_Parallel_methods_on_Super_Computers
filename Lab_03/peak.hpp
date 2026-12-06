
/**
 * @file peak.hpp
 * @brief Теоретическая пиковая производительность CPU и GPU.
 *
 * @details Peak = 2 (FMA) x частота x число устройств x число ядер.
 *          Для GPU: число ядер = число SM x число FP32/FP64-ядер в одном SM.
 *          Для CPU: частота x ядра x FLOP за такт на одно ядро.
 *
 *          Значение 0 означает "неизвестно": в CSV поле остаётся пустым.
 *
 *          Автоопределение можно переопределить переменными окружения:
 *
 *          | Переменная | Назначение |
 *          |---|---|
 *          | LAB_GPU_FP32_PER_SM | FP32-ядер на SM |
 *          | LAB_GPU_FP64_PER_SM | FP64-ядер на SM |
 *          | LAB_GPU_CLOCK_MHZ | Частота GPU, МГц |
 *          | LAB_CPU_PCORE_CPU | Логический CPU для закрепления (P-core) |
 *          | LAB_CPU_PCORE_CLOCK_GHZ | Частота P-core, ГГц |
 *          | LAB_CPU_PCORE_FP32_FLOPS_PER_CYCLE | FP32 FLOP/такт P-core |
 *          | LAB_CPU_PCORE_FP64_FLOPS_PER_CYCLE | FP64 FLOP/такт P-core |
 *          | LAB_CPU_ECORE_CPU | Логический CPU (E-core) |
 *          | LAB_CPU_ECORE_CLOCK_GHZ | Частота E-core, ГГц |
 *          | LAB_CPU_ECORE_FP32_FLOPS_PER_CYCLE | FP32 FLOP/такт E-core |
 *          | LAB_CPU_ECORE_FP64_FLOPS_PER_CYCLE | FP64 FLOP/такт E-core |
 *
 * @author F.A.S.T. DEVELOPMENT aka Ямщиков Владимир, группа 26162.
 * @date 02.12.2026.
 * @version 3.2.
 */

#pragma once

#include <string>
#include <string_view>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

#ifdef __linux__
#include <filesystem>
#endif

namespace peak {

/**
 * @brief Имена переменных окружения для переопределения параметров.
 */
namespace env {
    constexpr std::string_view GPU_FP32_PER_SM = "LAB_GPU_FP32_PER_SM";
    constexpr std::string_view GPU_FP64_PER_SM = "LAB_GPU_FP64_PER_SM";
    constexpr std::string_view GPU_CLOCK_MHZ = "LAB_GPU_CLOCK_MHZ";

    constexpr std::string_view CPU_PCORE_CPU = "LAB_CPU_PCORE_CPU";
    constexpr std::string_view CPU_PCORE_CLOCK_GHZ = "LAB_CPU_PCORE_CLOCK_GHZ";
    constexpr std::string_view CPU_PCORE_FP32_FLOPS_PER_CYCLE = "LAB_CPU_PCORE_FP32_FLOPS_PER_CYCLE";
    constexpr std::string_view CPU_PCORE_FP64_FLOPS_PER_CYCLE = "LAB_CPU_PCORE_FP64_FLOPS_PER_CYCLE";

    constexpr std::string_view CPU_ECORE_CPU = "LAB_CPU_ECORE_CPU";
    constexpr std::string_view CPU_ECORE_CLOCK_GHZ = "LAB_CPU_ECORE_CLOCK_GHZ";
    constexpr std::string_view CPU_ECORE_FP32_FLOPS_PER_CYCLE = "LAB_CPU_ECORE_FP32_FLOPS_PER_CYCLE";
    constexpr std::string_view CPU_ECORE_FP64_FLOPS_PER_CYCLE = "LAB_CPU_ECORE_FP64_FLOPS_PER_CYCLE";
}

/**
 * @brief Константы по умолчанию и служебные значения.
 */
namespace defaults {
    constexpr int UNKNOWN_CPU_ID = -1;
    constexpr double UNKNOWN_CLOCK = 0.0;
    constexpr int CORE_TYPE_UNKNOWN = 0;
    constexpr int CORE_TYPE_ECORE = 1;
    constexpr int CORE_TYPE_PCORE = 2;
}

/** @brief Исходные данные и пик GPU для выбранной точности. */
struct GpuPeak {
    int smCount = 0;                    ///< Число потоковых мультипроцессоров (SM).
    int fp32PerSM = 0;                  ///< FP32-ядер в одном SM (0 — неизвестно).
    int fp64PerSM = 0;                  ///< FP64-ядер в одном SM (0 — неизвестно).
    double clockMHz = defaults::UNKNOWN_CLOCK; ///< Частота из CUDA Runtime, МГц.
    double peakFP32TFLOPS = defaults::UNKNOWN_CLOCK; ///< Теоретический пик FP32, TFLOPS.
    double peakFP64TFLOPS = defaults::UNKNOWN_CLOCK; ///< Теоретический пик FP64, TFLOPS.
};

/** @brief Пик одного типа ядер CPU.
 *
 * @details Linux: P-core или E-core.
 *          Windows: группа одинаковых ядер процессора.
 */
struct CpuCorePeak {
    int coreCount = 0;                   ///< Число физических ядер данного типа.
    std::string clockSource = "unknown"; ///< Источник информации о частоте.
    int cpuId = defaults::UNKNOWN_CPU_ID;///< Логический CPU для закрепления.

    double clockGHz = defaults::UNKNOWN_CLOCK; ///< Максимальная частота ядра, ГГц.
    int fp32FlopsPerCycle = 0;           ///< FP32 FLOP за такт на ядро.
    int fp64FlopsPerCycle = 0;           ///< FP64 FLOP за такт на ядро.

    double peakFP32GFLOPS = defaults::UNKNOWN_CLOCK;    ///< Пик одного физического ядра FP32, GFLOPS.
    double peakFP64GFLOPS = defaults::UNKNOWN_CLOCK;    ///< Пик одного физического ядра FP64, GFLOPS.
    double aggregateFP32GFLOPS = defaults::UNKNOWN_CLOCK; ///< Суммарный пик FP32, GFLOPS.
    double aggregateFP64GFLOPS = defaults::UNKNOWN_CLOCK; ///< Суммарный пик FP64, GFLOPS.
};

/** @brief Сводная информация о пиковой производительности CPU. */
struct CpuPeak {
    CpuCorePeak pCore; ///< Производительные ядра (Linux: P-cores; Windows: основные ядра CPU).
    CpuCorePeak eCore; ///< Энергоэффективные ядра (Linux: E-cores; Windows: не используется).
    bool hybridTopologyDetected = false; ///< true, если обнаружены оба типа ядер.
};

#ifdef _WIN32

/**
 * @brief Информация об одном логическом процессоре Windows.
 *
 * @details cpuId — порядковый номер логического CPU в результирующем списке.
 *          group и processorNumber — реальные координаты Windows processor group.
 *
 * @note Внутренняя структура модуля, используемая для парсинга топологии Windows API.
 */
struct WindowsCpuInfo {
    int cpuId = -1;
    WORD group = 0;
    BYTE processorNumber = 0;
};

/**
 * @brief Топология Windows CPU.
 *
 * @details Содержит список логических процессоров и общее количество физических ядер,
 *          полученное через Windows API GetLogicalProcessorInformationEx.
 */
struct WindowsCpuTopology {
    std::vector<WindowsCpuInfo> logicalCpus;
    int physicalCoreCount = 0;
};

#endif

#ifdef __linux__

/**
 * @brief Сведения о топологии конкретного логического CPU, прочитанные из sysfs.
 *
 * @details Используется в Linux для хранения информации, полученной из каталогов
 *          /sys/devices/system/cpu/cpuN.
 *
 * @note Внутренняя структура модуля, используемая для агрегации данных из sysfs и CPUID.
 */
struct CpuTopologyInfo {
    int cpuId = -1;
    int coreType = 0;
    int packageId = 0;
    int coreId = -1;
    double clockGHz = 0.0;
    std::string clockSource = "unknown";
};

#endif

/**
 * @brief Внутренние функции определения характеристик CPU и GPU.
 *
 * @details Объявления вспомогательных функций вынесены в заголовок,
 *          чтобы интерфейс и реализация находились в разных файлах.
 */
namespace detail {

/**
 * @brief Положительное число из переменной окружения либо fallback.
 *
 * @param name Имя переменной окружения.
 * @param fallback Значение, если переменная не задана или некорректна.
 * @return Разобранное положительное значение либо fallback.
 *
 * @note Нечисловой «мусор», незакрытый хвост и значения <= 0 отвергаются
 *       с предупреждением в stderr.
 */
[[nodiscard]] double envOr(std::string_view name, double fallback) noexcept;

/**
 * @brief FP32/FP64-ядра в одном SM по Compute Capability.
 *
 * CUDA Runtime не сообщает эти числа, они берутся из описаний архитектур NVIDIA:
 *
 * | CC | Архитектура | FP32/SM | FP64/SM |
 * |---|---|---|---|
 * | 5.x | Maxwell | 128 | 4 |
 * | 6.0 | GP100 | 64 | 32 |
 * | 6.x (кроме 6.0) | Pascal | 128 | 4 |
 * | 7.0 | GV100 | 64 | 32 |
 * | 7.5 | Turing | 64 | 2 |
 * | 8.0 | A100, A30 | 64 | 32 |
 * | 8.6 / 8.7 / 8.9 | Ampere GA10x, Orin, Ada | 128 | 2 |
 * | 9.x | Hopper | 128 | 64 |
 * | 12.0 | Blackwell (consumer) | 128 | 2 |
 *
 * @param major Старшая версия Compute Capability.
 * @param minor Младшая версия Compute Capability.
 * @param[out] fp32 Число FP32-ядер на SM.
 * @param[out] fp64 Число FP64-ядер на SM.
 *
 * @note Для неизвестной архитектуры остаются нули; значения можно
 *       переопределить через LAB_GPU_FP32_PER_SM / LAB_GPU_FP64_PER_SM.
 */
void coresPerSM(int major, int minor, int& fp32, int& fp64) noexcept;

#ifdef _WIN32

/**
 * @brief Сообщаемая базовая частота CPU в ГГц из Windows Registry.
 *
 * @return Частота в ГГц; 0.0, если определить не удалось.
 *
 * @note Значение Registry "~MHz" не является гарантированной
 *       максимальной Boost-частотой.
 */
[[nodiscard]] double cpuClockGHz() noexcept;

#endif

/**
 * @brief Определяет FP32 FLOP/cycle для известных AMD Zen.
 *
 * @return 32 для Zen 4, 64 для Zen 5,
 *         -1 для AMD с неизвестной моделью,
 *          0 для не-AMD или неподдерживаемой платформы.
 */
[[nodiscard]] int amdZenFp32FlopsPerCycle() noexcept;

/**
 * @brief FP32-операций за такт на ядро по набору SIMD-инструкций.
 *
 * Оценка предполагает два векторных FMA-устройства на ядро:
 * - AVX-512: 2 x 16 lanes x 2 FLOP = 64;
 * - AVX2 + FMA: 2 x 8 lanes x 2 FLOP = 32;
 * - AVX (без FMA): 16;
 * - иначе (SSE): 8.
 *
 * @return Оценка FLOP/такт; 0 на не-x86 платформах.
 *
 * @note Детектирование выполняется на текущем ядре. Для E-core оценка
 *       может быть завышена — задавайте LAB_CPU_ECORE_FP32_FLOPS_PER_CYCLE.
 */
[[nodiscard]] int cpuFp32FlopsPerCycle() noexcept;

/**
 * @brief Положительное целое из переменной окружения либо fallback.
 *
 * @param name Имя переменной окружения.
 * @param fallback Значение по умолчанию.
 * @return Значение в диапазоне [1, INT_MAX] либо fallback.
 */
[[nodiscard]] int envIntOr(std::string_view name, int fallback) noexcept;

/**
 * @brief Неотрицательный id логического CPU из переменной окружения либо fallback.
 *
 * @param name Имя переменной окружения.
 * @param fallback Значение по умолчанию (допускается -1 как «неизвестно»).
 * @return Id CPU; на Linux дополнительно ограничивается CPU_SETSIZE.
 */
[[nodiscard]] int envCpuIdOr(std::string_view name, int fallback) noexcept;

#ifdef __linux__

/**
 * @brief Читает частоту указанного логического CPU в ГГц.
 *
 * @details Сначала используется cpuinfo_max_freq из sysfs.
 *          Если файл недоступен, функция ищет cpu MHz именно
 *          для указанного processor в /proc/cpuinfo.
 *
 * @param cpuId Номер логического CPU.
 * @param source Источник информации о частоте.
 *
 * @return Максимальная частота из sysfs либо текущая частота
 *         из /proc/cpuinfo; 0.0, если определить не удалось.
 *
 * @note Значение из /proc/cpuinfo — текущая, а не максимальная
 *       частота. Она может меняться во время работы процессора.
 */
[[nodiscard]] double readCpuClockGHz(int cpuId, std::string& source) noexcept;

#endif

#ifdef _WIN32

/**
 * @brief Получает топологию физических и логических процессоров Windows.
 *
 * @details Использует GetLogicalProcessorInformationEx.
 *          Каждая запись RelationProcessorCore соответствует физическому
 *          ядру, а GroupMask содержит логические процессоры этого ядра.
 *
 * @return Топология CPU. Пустая структура при ошибке API.
 */
[[nodiscard]] WindowsCpuTopology readWindowsCpuTopology() noexcept;

/**
 * @brief Определяет пик CPU в Windows.
 *
 * @details Предполагается однородная топология CPU:
 *          все физические ядра имеют одинаковую архитектуру.
 *
 *          Частота по умолчанию берётся из Windows Registry (~MHz).
 *          Она является сообщаемой базовой частотой, а не гарантированной
 *          максимальной Turbo-частотой.
 *
 *          SIMD-возможности определяются через CPUID/XGETBV.
 *
 * @return Пик CPU в поле pCore. Поле eCore остаётся пустым.
 */
[[nodiscard]] CpuPeak detectWindowsCpuPeak();

#endif

#ifdef __linux__

/**
 * @brief Безопасно читает одно целое число из файла в sysfs.
 *
 * @param path Путь к файлу.
 * @param[out] value Прочитанное значение.
 * @return true при успешном чтении; false, если файла нет или содержимое не число.
 */
[[nodiscard]] bool readIntFile(const std::filesystem::path& path, int& value) noexcept;

/**
 * @brief Определяет тип ядра через Intel CPUID leaf 0x1A.
 *
 * @details CPUID.(EAX=1AH, ECX=0): EAX[31:24] содержит native model ID
 *          текущего ядра: 0x40 — Intel Core (P-core), 0x20 — Intel Atom
 *          (E-core).
 *
 * @param cpuId Номер логического CPU для опроса.
 * @return 2 — P-core, 1 — E-core, 0 — определить не удалось.
 */
[[nodiscard]] int readIntelCoreTypeOnCpu(int cpuId) noexcept;

/**
 * @brief Определяет FP32 FLOP/cycle на конкретном логическом CPU.
 *
 * @details Временно закрепляет текущий поток на cpuId, выполняет CPUID
 *          и восстанавливает исходную affinity.
 *
 * @param cpuId Номер логического CPU.
 * @return FLOP/cycle либо 0, если определить не удалось.
 */
[[nodiscard]] int cpuFp32FlopsPerCycleOnCpu(int cpuId) noexcept;

/**
 * @brief Считывает топологию всех логических CPU из sysfs.
 *
 * @details Для каждого CPU читаются core_type, physical_package_id,
 *          core_id и частота. Если ядро не отдало core_type,
 *          тип определяется через CPUID.
 *
 * @return Вектор сведений по каждому логическому CPU.
 */
[[nodiscard]] std::vector<CpuTopologyInfo> readCpuTopology() noexcept;

/**
 * @brief Собирает пик ядер (P или E) для Linux заданного типа из прочитанной топологии.
 *
 * @details Физические ядра дедуплицируются по паре (packageId, coreId).
 *
 * @param topology Сведения обо всех логических CPU.
 * @param wantedCoreType Искомый тип: 2 — P-core, 1 — E-core.
 * @param cpuEnv Имя env-переменной для выбора логического CPU.
 * @param clockEnv Имя env-переменной частоты, ГГц.
 * @param fp32Env Имя env-переменной FP32 FLOP/такт.
 * @param fp64Env Имя env-переменной FP64 FLOP/такт.
 * @return Заполненная структура пика.
 */
[[nodiscard]] CpuCorePeak detectLinuxCoreType(
    const std::vector<CpuTopologyInfo>& topology,
    int wantedCoreType,
    std::string_view cpuEnv,
    std::string_view clockEnv,
    std::string_view fp32Env,
    std::string_view fp64Env);

#endif

} // namespace detail

/**
 * @brief Определяет теоретическую пиковую производительность GPU.
 *
 * @param device Идентификатор CUDA-устройства.
 * @return Заполненная структура GpuPeak с характеристиками и пиковыми значениями TFLOPS; нулевые поля — неизвестные значения.
 *
 * @throws CudaError при ошибке получения свойств устройства.
 *
 * @note Значения fp32PerSM / fp64PerSM / clockMHz могут быть переопределены
 *       переменными окружения LAB_GPU_* (см. описание файла).
 */
[[nodiscard]] GpuPeak detectGpuPeak(int device);

/**
 * @brief Определяет топологию и теоретическую пиковую производительность CPU.
 *
 * @return Заполненная структура CpuPeak с характеристиками P-ядер и E-ядер.
 *
 * @note Linux: топология из sysfs + CPUID.
 *       Windows: топология через GetLogicalProcessorInformationEx
 *       и SIMD-возможности через CPUID/XGETBV.
 *       При неизвестной топологии поля остаются нулевыми.
 */
[[nodiscard]] CpuPeak detectCpuPeak();

} // namespace peak
