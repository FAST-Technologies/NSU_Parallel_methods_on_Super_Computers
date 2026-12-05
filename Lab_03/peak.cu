/**
 * @file peak.cu
 * @brief Определение теоретической пиковой производительности CPU и GPU.
 *
 * @details GPU: свойства устройства CUDA + таблица ядер на SM по Compute
 *          Capability. CPU (Linux): топология из sysfs, тип ядра из
 *          core_type или Intel CPUID leaf 0x1A, частота из cpufreq,
 *          FLOP/такт — оценка по SIMD-набору инструкций.
 *
 * @author F.A.S.T. DEVELOPMENT aka Ямщиков Владимир, группа 26162.
 * @date 02.12.2026.
 * @version 3.1.
 */

#include "peak.hpp"

#include "config.hpp"
#include "cuda_utils.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <vector>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <type_traits>
#include <set>
#include <utility>
#include <cstring>
#include <sstream>

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#endif

#ifdef __linux__
#include <filesystem>
#include <sched.h>

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#endif

namespace {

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
double envOr(const char* name, double fallback)
{
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0') {
        return fallback;
    }
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value > 0.0)) {
        std::cerr << "Warning: ignoring invalid " << name << "=" << text << '\n';
        return fallback;
    }
    return value;
}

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
void coresPerSM(int major, int minor, int& fp32, int& fp64)
{
    fp32 = 0;
    fp64 = 0;
    if (major == 5) { fp32 = 128; fp64 = 4; }                          // Maxwell
    else if (major == 6 && minor == 0) { fp32 = 64;  fp64 = 32; }      // GP100
    else if (major == 6) { fp32 = 128; fp64 = 4; }                     // Pascal
    else if (major == 7 && minor == 0) { fp32 = 64;  fp64 = 32; }      // GV100
    else if (major == 7 && minor == 5) { fp32 = 64;  fp64 = 2; }       // Turing
    else if (major == 8 && minor == 0) { fp32 = 64;  fp64 = 32; }      // A100, A30
    else if (major == 8 && (minor == 6 || minor == 7 || minor == 9)) {
        fp32 = 128; fp64 = 2;                                          // Ampere, Ada
    }
    else if (major == 9) { fp32 = 128; fp64 = 64; }                    // Hopper
    else if (major == 12 && minor == 0) { fp32 = 128; fp64 = 2; }      // Blackwell
}

#ifdef _WIN32

/**
 * @brief Сообщаемая базовая частота CPU в ГГц из Windows Registry.
 *
 * @return Частота в ГГц; 0.0, если определить не удалось.
 *
 * @note Значение Registry "~MHz" не является гарантированной
 *       максимальной Boost-частотой.
 */
double cpuClockGHz()
{
    DWORD mhz = 0;
    DWORD size = sizeof(mhz);

    if (RegGetValueA(
            HKEY_LOCAL_MACHINE,
            "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
            "~MHz",
            RRF_RT_REG_DWORD,
            nullptr,
            &mhz,
            &size) == ERROR_SUCCESS) {
        return mhz / 1000.0;
    }

    return 0.0;
}

#endif


/**
 * @brief Определяет FP32 FLOP/cycle для известных AMD Zen.
 *
 * @return 32 для Zen 4, 64 для Zen 5,
 *         -1 для AMD с неизвестной моделью,
 *          0 для не-AMD или неподдерживаемой платформы.
 */
int amdZenFp32FlopsPerCycle()
{
#if defined(_MSC_VER)

    int regs[4] = {};

    __cpuid(regs, 0);

    char vendor[13] = {};
    std::memcpy(vendor,     &regs[1], 4); // EBX
    std::memcpy(vendor + 4, &regs[3], 4); // EDX
    std::memcpy(vendor + 8, &regs[2], 4); // ECX

    if (std::string(vendor) != "AuthenticAMD") {
        return 0;
    }

    __cpuidex(regs, 1, 0);
    const unsigned int signature =
        static_cast<unsigned int>(regs[0]);

#elif defined(__x86_64__) || defined(__i386__)

    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;

    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx)) {
        return 0;
    }

    char vendor[13] = {};
    std::memcpy(vendor,     &ebx, 4);
    std::memcpy(vendor + 4, &edx, 4);
    std::memcpy(vendor + 8, &ecx, 4);

    if (std::string(vendor) != "AuthenticAMD") {
        return 0;
    }

    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return -1;
    }

    const unsigned int signature = eax;

#else
    return 0;
#endif

    const unsigned int baseFamily =
        (signature >> 8) & 0xF;

    const unsigned int baseModel =
        (signature >> 4) & 0xF;

    const unsigned int extFamily =
        (signature >> 20) & 0xFF;

    const unsigned int extModel =
        (signature >> 16) & 0xF;

    const unsigned int family =
        (baseFamily == 0xF)
            ? baseFamily + extFamily
            : baseFamily;

    const unsigned int model =
        (baseFamily == 0x6 || baseFamily == 0xF)
            ? (extModel << 4) | baseModel
            : baseModel;

    // AMD Family 19h: известные модели Zen 4.
    if (family == 0x19 &&
        ((model >= 0x10 && model <= 0x1F) ||
         (model >= 0x60 && model <= 0x7F) ||
         (model >= 0xA0 && model <= 0xAF))) {
        return 32;
    }

    // AMD Family 1Ah: известные модели Zen 5.
    // Модели 50h–5Fh намеренно не включены.
    if (family == 0x1A &&
        ((model <= 0x4F) ||
         (model >= 0x60 && model <= 0x7F) ||
         (model >= 0xD0 && model <= 0xD7))) {
        return 64;
    }

    return -1;
}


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

int cpuFp32FlopsPerCycle()
{
#if defined(_MSC_VER)

    int regs[4] = {};

    __cpuid(regs, 0);
    const int maxLeaf = regs[0];

    if (maxLeaf < 1) {
        return 8;
    }

    __cpuidex(regs, 1, 0);

    const unsigned int ecx =
        static_cast<unsigned int>(regs[2]);

    const bool fma = (ecx & (1u << 12)) != 0;
    const bool osxsave = (ecx & (1u << 27)) != 0;
    const bool avx = (ecx & (1u << 28)) != 0;

    if (!avx || !osxsave) {
        return 8;
    }

    const unsigned long long xcr0 = _xgetbv(0);

    const bool avxStateEnabled =
        (xcr0 & 0x6) == 0x6;

    if (!avxStateEnabled) {
        return 8;
    }

    bool avx2 = false;
    bool avx512 = false;

    if (maxLeaf >= 7) {
        __cpuidex(regs, 7, 0);

        const unsigned int ebx =
            static_cast<unsigned int>(regs[1]);

        avx2 = (ebx & (1u << 5)) != 0;
        avx512 = (ebx & (1u << 16)) != 0;
    }

    const bool avx512StateEnabled =
        (xcr0 & 0xE6) == 0xE6;

#elif defined(__x86_64__) || defined(__i386__)

    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;

    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return 8;
    }

    const bool fma = (ecx & (1u << 12)) != 0;
    const bool osxsave = (ecx & (1u << 27)) != 0;
    const bool avx = (ecx & (1u << 28)) != 0;

    if (!avx || !osxsave) {
        return 8;
    }

    unsigned int xcr0Low = 0;
    unsigned int xcr0High = 0;

    // XGETBV(0): состояние регистров, разрешённое ОС.
    asm volatile(
        "xgetbv"
        : "=a"(xcr0Low), "=d"(xcr0High)
        : "c"(0)
    );

    const unsigned long long xcr0 =
        (static_cast<unsigned long long>(xcr0High) << 32) |
        xcr0Low;

    const bool avxStateEnabled = (xcr0 & 0x6) == 0x6;

    if (!avxStateEnabled) {
        return 8;
    }

    unsigned int maxLeaf = __get_cpuid_max(0, nullptr);

    bool avx2 = false;
    bool avx512 = false;

    if (maxLeaf >= 7) {
        __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);

        avx2 = (ebx & (1u << 5)) != 0;
        avx512 = (ebx & (1u << 16)) != 0;
    }

    const bool avx512StateEnabled =
        (xcr0 & 0xE6) == 0xE6;

#else
    return 0;
#endif

    // Сначала проверяем микроархитектуру AMD.
    const int amdFp32 = amdZenFp32FlopsPerCycle();

    if (amdFp32 > 0) {
        return amdFp32;
    }

    // Неизвестная AMD-модель с AVX-512:
    // не выдаём потенциально завышенный theoretical peak.
    if (amdFp32 < 0 && avx512) {
        return 0;
    }

    // Intel и остальные известные модели:
    // оставляем существующую оценку по SIMD.
    if (avx512 && avx512StateEnabled && fma) {
        return 64;
    }

    if (avx2 && fma) {
        return 32;
    }

    if (avx) {
        return 16;
    }

    return 8;
}

/**
 * @brief Положительное целое из переменной окружения либо fallback.
 *
 * @param name Имя переменной окружения.
 * @param fallback Значение по умолчанию.
 * @return Значение в диапазоне [1, INT_MAX] либо fallback.
 */
int envIntOr(const char* name, int fallback)
{
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0') {
        return fallback;
    }

    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);

    if (end == text || *end != '\0' || value <= 0 ||
        value > std::numeric_limits<int>::max()) {
        std::cerr << "Warning: ignoring invalid "
                  << name << "=" << text << '\n';
        return fallback;
    }

    return static_cast<int>(value);
}

/**
 * @brief Неотрицательный id логического CPU из переменной окружения либо fallback.
 *
 * @param name Имя переменной окружения.
 * @param fallback Значение по умолчанию (допускается -1 как «неизвестно»).
 * @return Id CPU; на Linux дополнительно ограничивается CPU_SETSIZE.
 */
int envCpuIdOr(const char* name, int fallback)
{
    const char* text = std::getenv(name);

    if (text == nullptr || *text == '\0') {
        return fallback;
    }

    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);

    if (end == text || *end != '\0' || value < 0 ||
        value > std::numeric_limits<int>::max()) {
        std::cerr << "Warning: ignoring invalid "
                  << name << "=" << text << '\n';
        return fallback;
    }

#ifdef __linux__
    if (value >= CPU_SETSIZE) {
        std::cerr << "Warning: ignoring invalid "
                  << name << "=" << text << '\n';
        return fallback;
    }
#endif

    return static_cast<int>(value);
}


#ifdef __linux__

/**
 * @brief Читает частоту указанного логического CPU в ГГц.
 *
 * @details Сначала используется cpuinfo_max_freq из sysfs.
 *          Если файл недоступен, функция ищет cpu MHz именно
 *          для указанного processor в /proc/cpuinfo.
 *
 * @param cpuId Номер логического CPU.
 *
 * @return Максимальная частота из sysfs либо текущая частота
 *         из /proc/cpuinfo; 0.0, если определить не удалось.
 *
 * @note Значение из /proc/cpuinfo — текущая, а не максимальная
 *       частота. Она может меняться во время работы процессора.
 */
double readCpuClockGHz(int cpuId, std::string& source)
{
    source = "unknown";
    if (cpuId < 0) {
        return 0.0;
    }

    // 1. Предпочтительный источник: максимальная частота из sysfs.
    const std::string path =
        "/sys/devices/system/cpu/cpu" + std::to_string(cpuId) +
        "/cpufreq/cpuinfo_max_freq";

    std::ifstream maxFreqFile(path);
    double kHz = 0.0;

    if (maxFreqFile >> kHz && kHz > 0.0) {
        source = "sysfs cpuinfo_max_freq";
        return kHz / 1.0e6;
    }

    // 2. Резервный источник: текущая частота нужного CPU.
    std::ifstream cpuInfoFile("/proc/cpuinfo");
    if (!cpuInfoFile) {
        return 0.0;
    }

    std::string line;
    int currentProcessor = -1;

    while (std::getline(cpuInfoFile, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }

        // Убираем пробелы вокруг имени поля.
        const std::string key = line.substr(0, colon);
        const auto keyBegin = key.find_first_not_of(" \\t");
        if (keyBegin == std::string::npos) {
            continue;
        }

        const auto keyEnd = key.find_last_not_of(" \\t");
        const std::string field =
            key.substr(keyBegin, keyEnd - keyBegin + 1);

        const std::string value = line.substr(colon + 1);

        if (field == "processor") {
            try {
                currentProcessor = std::stoi(value);
            }
            catch (const std::exception&) {
                currentProcessor = -1;
            }
        }
        else if (field == "cpu MHz" && currentProcessor == cpuId) {
            std::istringstream valueStream(value);
            double MHz = 0.0;

            if (valueStream >> MHz && MHz > 0.0) {
                source = "/proc/cpuinfo cpu MHz";
                return MHz / 1000.0;
            }
        }
    }

    return 0.0;
}

#endif

#ifdef _WIN32

/**
 * @brief Информация об одном логическом процессоре Windows.
 *
 * cpuId — порядковый номер логического CPU в результирующем списке.
 * group и processorNumber — реальные координаты Windows processor group.
 */
struct WindowsCpuInfo {
    int cpuId = -1;
    WORD group = 0;
    BYTE processorNumber = 0;
};

/**
 * @brief Топология Windows CPU.
 */
struct WindowsCpuTopology {
    std::vector<WindowsCpuInfo> logicalCpus;
    int physicalCoreCount = 0;
};

/**
 * @brief Получает топологию физических и логических процессоров Windows.
 *
 * @details Использует GetLogicalProcessorInformationEx.
 *          Каждая запись RelationProcessorCore соответствует физическому
 *          ядру, а GroupMask содержит логические процессоры этого ядра.
 *
 * @return Топология CPU. Пустая структура при ошибке API.
 */
WindowsCpuTopology readWindowsCpuTopology()
{
    WindowsCpuTopology result;

    DWORD bufferSize = 0;

    GetLogicalProcessorInformationEx(
        RelationProcessorCore,
        nullptr,
        &bufferSize
    );

    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER ||
        bufferSize == 0) {
        return result;
    }

    std::vector<BYTE> buffer(bufferSize);

    auto* first =
        reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
            buffer.data()
        );

    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            first,
            &bufferSize)) {
        return result;
    }

    BYTE* current = buffer.data();
    BYTE* end = current + bufferSize;

    while (current + sizeof(DWORD) * 2 <= end) {
        auto* entry =
            reinterpret_cast<
                PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX
            >(current);

        if (entry->Size == 0 ||
            current + entry->Size > end) {
            break;
        }

        if (entry->Relationship == RelationProcessorCore) {
            const PROCESSOR_RELATIONSHIP& processor =
                entry->Processor;

            bool coreHasLogicalProcessors = false;

            for (WORD groupIndex = 0;
                 groupIndex < processor.GroupCount;
                 ++groupIndex) {

                const GROUP_AFFINITY& groupMask =
                    processor.GroupMask[groupIndex];

                const KAFFINITY mask = groupMask.Mask;

                for (int bit = 0;
                     bit < static_cast<int>(
                         sizeof(KAFFINITY) * 8
                     );
                     ++bit) {

                    const KAFFINITY bitMask =
                        static_cast<KAFFINITY>(1) << bit;

                    if ((mask & bitMask) == 0) {
                        continue;
                    }

                    WindowsCpuInfo cpu;

                    cpu.cpuId = static_cast<int>(
                        result.logicalCpus.size()
                    );

                    cpu.group = groupMask.Group;
                    cpu.processorNumber =
                        static_cast<BYTE>(bit);

                    result.logicalCpus.push_back(cpu);
                    coreHasLogicalProcessors = true;
                }
            }

            if (coreHasLogicalProcessors) {
                ++result.physicalCoreCount;
            }
        }

        current += entry->Size;
    }

    return result;
}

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
CpuPeak detectWindowsCpuPeak()
{
    CpuPeak peak;

    const WindowsCpuTopology topology =
        readWindowsCpuTopology();

    if (topology.physicalCoreCount <= 0 ||
        topology.logicalCpus.empty()) {

        std::cerr
            << "Warning: Windows CPU topology was not detected. "
            << "CPU theoretical peak is unavailable.\n";

        return peak;
    }

    CpuCorePeak& cpu = peak.pCore;

    cpu.coreCount = topology.physicalCoreCount;

    // По умолчанию выбираем первый обнаруженный логический CPU.
    // LAB_CPU_PCORE_CPU позволяет выбрать другой порядковый номер.
    cpu.clockSource = "Windows Registry ~MHz";
    cpu.cpuId = envCpuIdOr(
        "LAB_CPU_PCORE_CPU",
        topology.logicalCpus.front().cpuId
    );

    if (cpu.cpuId >=
        static_cast<int>(topology.logicalCpus.size())) {

        std::cerr
            << "Warning: LAB_CPU_PCORE_CPU is outside the "
            << "detected Windows CPU topology. Using CPU 0.\n";

        cpu.cpuId = topology.logicalCpus.front().cpuId;
    }

    // Windows Registry ~MHz — сообщаемая частота.
    // Это не гарантированная максимальная Boost-частота.
    cpu.clockGHz = envOr(
        "LAB_CPU_PCORE_CLOCK_GHZ",
        cpuClockGHz()
    );

    const int detectedFp32 =
        cpuFp32FlopsPerCycle();

    cpu.fp32FlopsPerCycle = envIntOr(
        "LAB_CPU_PCORE_FP32_FLOPS_PER_CYCLE",
        detectedFp32
    );

    // FP64/FP32 = 1/2 — модельное предположение.
    cpu.fp64FlopsPerCycle = envIntOr(
        "LAB_CPU_PCORE_FP64_FLOPS_PER_CYCLE",
        cpu.fp32FlopsPerCycle / 2
    );

    if (cpu.clockGHz > 0.0 &&
        cpu.fp32FlopsPerCycle > 0) {

        cpu.peakFP32GFLOPS =
            cpu.clockGHz * cpu.fp32FlopsPerCycle;

        cpu.aggregateFP32GFLOPS =
            cpu.peakFP32GFLOPS * cpu.coreCount;
    }

    if (cpu.clockGHz > 0.0 &&
        cpu.fp64FlopsPerCycle > 0) {

        cpu.peakFP64GFLOPS =
            cpu.clockGHz * cpu.fp64FlopsPerCycle;

        cpu.aggregateFP64GFLOPS =
            cpu.peakFP64GFLOPS * cpu.coreCount;
    }

    // На однородном AMD CPU нет разделения на P- и E-ядра.
    peak.hybridTopologyDetected = false;

    return peak;
}

#endif

#ifdef __linux__

/** @brief Сведения о топологии конкретного логического CPU, прочитанные из sysfs. */
struct CpuTopologyInfo {
    int cpuId = -1;      ///< Номер логического CPU (cpuN).
    int coreType = 0;    ///< Тип ядра: 1 = Atom/E-core, 2 = Core/P-core, 0 = неизвестно.
    int packageId = 0;   ///< Номер физического сокета.
    int coreId = -1;     ///< Id физического ядра внутри сокета; -1 — не прочитан.
    double clockGHz = 0.0; ///< Максимальная или текущая резервная частота, ГГц.
    std::string clockSource = "unknown";
};

/**
 * @brief Безопасно читает одно целое число из файла в sysfs.
 * @param path Путь к файлу.
 * @param[out] value Прочитанное значение.
 * @return true при успешном чтении; false, если файла нет или содержимое не число.
 */
bool readIntFile(const std::filesystem::path& path, int& value)
{
    std::ifstream file(path);
    return static_cast<bool>(file >> value);
}

#ifdef __linux__

/**
 * @brief Определяет тип ядра через Intel CPUID leaf 0x1A.
 *
 * @details CPUID.(EAX=1AH, ECX=0): EAX[31:24] содержит native model ID
 *          текущего ядра: 0x40 — Intel Core (P-core), 0x20 — Intel Atom
 *          (E-core). Leaf доступен на гибридных CPU (Alder Lake и новее).
 *
 *          CPUID возвращает данные того логического CPU, на котором
 *          выполняется инструкция, поэтому поток временно закрепляется на cpuId
 *          через sched_setaffinity; исходная маска обязательно
 *          восстанавливается.
 *
 * @param cpuId Номер логического CPU для опроса.
 * @return 2 — P-core, 1 — E-core, 0 — определить не удалось
 *         (не x86, leaf отсутствует, ошибка affinity).
 */
int readIntelCoreTypeOnCpu(int cpuId)
{
#if defined(__x86_64__) || defined(__i386__)

    if (cpuId < 0 || cpuId >= CPU_SETSIZE) {
        return 0;
    }

    cpu_set_t originalMask;
    cpu_set_t targetMask;

    if (sched_getaffinity(0, sizeof(originalMask), &originalMask) != 0) {
        return 0;
    }

    CPU_ZERO(&targetMask);
    CPU_SET(cpuId, &targetMask);

    if (sched_setaffinity(0, sizeof(targetMask), &targetMask) != 0) {
        return 0;
    }

    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;

    int result = 0;

    const unsigned int maxLeaf = __get_cpuid_max(0, nullptr);

    if (maxLeaf >= 0x1A &&
        __get_cpuid_count(0x1A, 0, &eax, &ebx, &ecx, &edx)) {

        const unsigned int coreType = (eax >> 24) & 0xFF;

        if (coreType == 0x40) {
            result = 2; // Intel Core / P-core
        }
        else if (coreType == 0x20) {
            result = 1; // Intel Atom / E-core
        }
    }

    // Обязательно восстанавливаем исходную affinity.
    if (sched_setaffinity(0, sizeof(originalMask), &originalMask) != 0) {
        std::cerr << "Warning: failed to restore CPU affinity\n";
    }

    return result;

#else
    (void)cpuId;
    return 0;
#endif
}

#endif

/**
 * @brief Определяет FP32 FLOP/cycle на конкретном логическом CPU.
 *
 * @details Временно закрепляет текущий поток на cpuId, выполняет CPUID
 *          и восстанавливает исходную affinity.
 *
 * @param cpuId Номер логического CPU.
 * @return FLOP/cycle либо 0, если определить не удалось.
 */
int cpuFp32FlopsPerCycleOnCpu(int cpuId)
{
#if defined(__x86_64__) || defined(__i386__)

    if (cpuId < 0 || cpuId >= CPU_SETSIZE) {
        return 0;
    }

    cpu_set_t originalMask;
    cpu_set_t targetMask;

    if (sched_getaffinity(0, sizeof(originalMask), &originalMask) != 0) {
        return 0;
    }

    CPU_ZERO(&targetMask);
    CPU_SET(cpuId, &targetMask);

    if (sched_setaffinity(0, sizeof(targetMask), &targetMask) != 0) {
        return 0;
    }

    // CPUID теперь выполняется на выбранном логическом CPU.
    int result = 0;

    const int coreType = readIntelCoreTypeOnCpu(cpuId);

    if (coreType == 2) {
        // Intel Core: P-core (Raptor Cove и аналогичные).
        result = 32;
    }
    else if (coreType == 1) {
        // Intel Atom: E-core (Gracemont).
        result = 16;
    }
    else {
        // Не гибридное Intel-ядро или другой производитель:
        // используем общую модель SIMD/AMD.
        result = cpuFp32FlopsPerCycle();
    }

    std::cerr
    << "[CPU SIMD] cpuId=" << cpuId
    << ", FP32 FLOP/cycle=" << result
    << '\n';

    if (sched_setaffinity(0, sizeof(originalMask), &originalMask) != 0) {
        std::cerr
            << "Warning: failed to restore CPU affinity "
            << "after SIMD detection on CPU " << cpuId << '\n';

        return 0;
    }

    return result;

#else
    (void)cpuId;
    return 0;
#endif
}

/**
 * @brief Считывает топологию всех логических CPU из sysfs.
 *
 * @details Обходит каталоги /sys/devices/system/cpu/cpuN (каталоги cpufreq,
 *          cpuidle и прочие служебные пропускаются по имени). Для каждого
 *          CPU читаются core_type, physical_package_id, core_id и частота.
 *          Если ядро не отдало core_type, тип определяется через CPUID
 *          leaf 0x1A с временной привязкой к этому CPU.
 *
 * @return Вектор сведений по каждому логическому CPU; пустой, если sysfs
 *         недоступен (например, в урезанных виртуальных окружениях).
 */
std::vector<CpuTopologyInfo> readCpuTopology()
{
    std::vector<CpuTopologyInfo> result;

    const std::filesystem::path root("/sys/devices/system/cpu");

    if (!std::filesystem::exists(root)) {
        return result;
    }

    for (const auto& entry : std::filesystem::directory_iterator(root)) {
        const std::string name = entry.path().filename().string();

        if (name.rfind("cpu", 0) != 0 || name.size() <= 3) {
            continue;
        }

        const std::string suffix = name.substr(3);

        if (!std::all_of(suffix.begin(), suffix.end(),
                         [](unsigned char c) {
                             return std::isdigit(c);
                         })) {
            continue;
        }

        CpuTopologyInfo info;
        info.cpuId = std::stoi(suffix);

        const auto topology = entry.path() / "topology";

        // core_type может отсутствовать — это не причина пропускать CPU.
        readIntFile(topology / "core_type", info.coreType);

        readIntFile(topology / "physical_package_id", info.packageId);
        readIntFile(topology / "core_id", info.coreId);

        info.clockGHz = readCpuClockGHz(
            info.cpuId,
            info.clockSource
        );

        // Если sysfs не предоставил тип, пробуем Intel CPUID leaf 0x1A.
        if (info.coreType == 0) {
            info.coreType = readIntelCoreTypeOnCpu(info.cpuId);
        }

        result.push_back(info);
    }

    return result;
}

/**
 * @brief Собирает пик ядер (P или E) для Linux заданного типа из прочитанной топологии.
 *
 * @details Физические ядра дедуплицируются по паре (packageId, coreId):
 *          SMT-двойники одного ядра считаются один раз. Для закрепления
 *          бенчмарка выбирается логический CPU с наибольшей доступной частотой
 *          (из sysfs или, при его отсутствии, текущей частотой из
 *          /proc/cpuinfo; либо значение из env). FP64 FLOP/такт по умолчанию оценивается
 *          как половина FP32 — это модельное предположение, а не
 *          аппаратное измерение.
 *
 * @param topology Сведения обо всех логических CPU.
 * @param wantedCoreType Искомый тип: 2 — P-core, 1 — E-core.
 * @param cpuEnv Имя env-переменной для выбора логического CPU.
 * @param clockEnv Имя env-переменной частоты, ГГц.
 * @param fp32Env Имя env-переменной FP32 FLOP/такт.
 * @param fp64Env Имя env-переменной FP64 FLOP/такт.
 * @return Заполненная структура пика; нулевые поля, если ядер типа нет.
 */
CpuCorePeak detectLinuxCoreType(
    const std::vector<CpuTopologyInfo>& topology,
    int wantedCoreType,
    const char* cpuEnv,
    const char* clockEnv,
    const char* fp32Env,
    const char* fp64Env)
{
    CpuCorePeak result;
    std::string bestClockSource = "unknown";

    std::set<std::pair<int, int>> physicalCores;

    double bestClock = 0.0;
    int bestCpu = -1;

    for (const auto& cpu : topology) {
        if (cpu.coreType != wantedCoreType) {
            continue;
        }

        // Учитываем только корректно прочитанные физические core_id.
        if (cpu.coreId >= 0) {
            physicalCores.insert({cpu.packageId, cpu.coreId});
        }

        // Выбираем CPU даже тогда, когда частота не прочиталась.
        if (bestCpu < 0 || cpu.clockGHz > bestClock) {
            bestClock = cpu.clockGHz;
            bestCpu = cpu.cpuId;
            bestClockSource = cpu.clockSource;
        }
    }

    result.coreCount = static_cast<int>(physicalCores.size());
    result.cpuId = envCpuIdOr(cpuEnv, bestCpu);

    const char* clockOverride = std::getenv(clockEnv);

    if (clockOverride != nullptr && *clockOverride != '\0') {
        result.clockGHz = envOr(clockEnv, bestClock);
        result.clockSource = "environment";
    }
    else {
        result.clockGHz = bestClock;
        result.clockSource = bestClockSource;
    }

    const int detectedFp32 = cpuFp32FlopsPerCycleOnCpu(result.cpuId);

    result.fp32FlopsPerCycle =
        envIntOr(fp32Env, detectedFp32);

    // По умолчанию FP64 оценивается как половина FP32.
    // Это модельное предположение, а не аппаратное измерение.
    result.fp64FlopsPerCycle =
        envIntOr(fp64Env, result.fp32FlopsPerCycle / 2);

    result.peakFP32GFLOPS =
        result.clockGHz * result.fp32FlopsPerCycle;

    result.peakFP64GFLOPS =
        result.clockGHz * result.fp64FlopsPerCycle;

    result.aggregateFP32GFLOPS =
        result.peakFP32GFLOPS * result.coreCount;

    result.aggregateFP64GFLOPS =
        result.peakFP64GFLOPS * result.coreCount;

    return result;
}

#endif

} // namespace

/**
 * @brief Определяет теоретический пик GPU (реализация).
 *
 * @note Порядок: свойства устройства -> частота через атрибут ->
 *       coresPerSM по Compute Capability -> env-переопределения ->
 *       формула 2 x МГц x SM x ядра / 1e6 = TFLOPS.
 */
GpuPeak detectGpuPeak(int device)
{
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

    int clockKHz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, device));

    GpuPeak peak;
    peak.smCount = properties.multiProcessorCount;
    coresPerSM(properties.major, properties.minor, peak.fp32PerSM, peak.fp64PerSM);

    peak.fp32PerSM = static_cast<int>(envOr("LAB_GPU_FP32_PER_SM", peak.fp32PerSM));
    peak.fp64PerSM = static_cast<int>(envOr("LAB_GPU_FP64_PER_SM", peak.fp64PerSM));
    peak.clockMHz = envOr("LAB_GPU_CLOCK_MHZ", clockKHz / 1000.0);

    // 2 операции (FMA) x МГц x SM x ядра = MFLOPS; / 1e6 = TFLOPS.
    const double base = 2.0 * peak.clockMHz * peak.smCount / 1.0e6;
    peak.peakFP32TFLOPS = base * peak.fp32PerSM;
    peak.peakFP64TFLOPS = base * peak.fp64PerSM;
    return peak;
}

/**
 * @brief Определяет топологию и теоретический пик CPU.
 *
 * @note Linux использует существующую реализацию sysfs + CPUID.
 *       Windows использует отдельную реализацию Windows API + CPUID.
 */
CpuPeak detectCpuPeak()
{
    CpuPeak peak;

#ifdef _WIN32

    return detectWindowsCpuPeak();

#elif defined(__linux__)
    const auto topology = readCpuTopology();

    if (!topology.empty()) {
        peak.pCore = detectLinuxCoreType(
            topology,
            2,
            "LAB_CPU_PCORE_CPU",
            "LAB_CPU_PCORE_CLOCK_GHZ",
            "LAB_CPU_PCORE_FP32_FLOPS_PER_CYCLE",
            "LAB_CPU_PCORE_FP64_FLOPS_PER_CYCLE"
        );

        peak.eCore = detectLinuxCoreType(
            topology,
            1,
            "LAB_CPU_ECORE_CPU",
            "LAB_CPU_ECORE_CLOCK_GHZ",
            "LAB_CPU_ECORE_FP32_FLOPS_PER_CYCLE",
            "LAB_CPU_ECORE_FP64_FLOPS_PER_CYCLE"
        );

        peak.hybridTopologyDetected =
            peak.pCore.coreCount > 0 &&
            peak.eCore.coreCount > 0;

        if (!peak.hybridTopologyDetected) {
            std::cerr
                << "Warning: CPU topology was only partially detected "
                << "or could not be classified. "
                << "P-core count: " << peak.pCore.coreCount
                << ", E-core count: " << peak.eCore.coreCount
                << '\n';
        }

        // Не подменяем неизвестную топологию фиктивным одним P-core.
        return peak;
    }
#endif
    std::cerr
        << "Warning: CPU topology was not detected. "
        << "CPU core counts and aggregate CPU peak are unavailable.\n";

    return peak;
}