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
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <type_traits>
#include <set>
#include <utility>
#include <cstring>
#include <sstream>

#ifdef _WIN32
#include <intrin.h>
#endif

#ifdef __linux__
#include <filesystem>
#include <sched.h>

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#endif

namespace peak {
namespace detail {
[[nodiscard]] double envOr(std::string_view name, double fallback) noexcept
{
    const char* text = std::getenv(name.data());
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

void coresPerSM(int major, int minor, int& fp32, int& fp64) noexcept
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

[[nodiscard]] int amdZenFp32FlopsPerCycle() noexcept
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


[[nodiscard]] int cpuFp32FlopsPerCycle() noexcept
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
    const int amdFp32 = amdZenFp32FlopsPerCycle();

    if (amdFp32 > 0) {
        return amdFp32;
    }

    // Неизвестная AMD-модель с AVX-512
    if (amdFp32 < 0 && avx512) {
        return 0;
    }

    // Intel и остальные известные модели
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

[[nodiscard]] int envIntOr(std::string_view name, int fallback) noexcept
{
    const char* text = std::getenv(name.data());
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

[[nodiscard]] int envCpuIdOr(std::string_view name, int fallback) noexcept
{
    const char* text = std::getenv(name.data());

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

#ifdef _WIN32

[[nodiscard]] double cpuClockGHz() noexcept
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
        return static_cast<double>(mhz) / 1000.0;
    }

    return peak::defaults::UNKNOWN_CLOCK;
}

[[nodiscard]] WindowsCpuTopology readWindowsCpuTopology() noexcept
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

[[nodiscard]] peak::CpuPeak detectWindowsCpuPeak()
{
    peak::CpuPeak peakData;

    const WindowsCpuTopology topology =
        readWindowsCpuTopology();

    if (topology.physicalCoreCount <= 0 ||
        topology.logicalCpus.empty()) {

        std::cerr
            << "Warning: Windows CPU topology was not detected. "
            << "CPU theoretical peak is unavailable.\n";

        return peakData;
    }

    peak::CpuCorePeak& cpu = peakData.pCore;
    cpu.coreCount = topology.physicalCoreCount;

    // По умолчанию выбираем первый обнаруженный логический CPU.
    // LAB_CPU_PCORE_CPU позволяет выбрать другой порядковый номер.
    cpu.clockSource = "Windows Registry ~MHz";
    cpu.cpuId = envCpuIdOr(peak::env::CPU_PCORE_CPU, topology.logicalCpus.front().cpuId);

    if (cpu.cpuId >=
        static_cast<int>(topology.logicalCpus.size())) {

        std::cerr
            << "Warning: LAB_CPU_PCORE_CPU is outside the "
            << "detected Windows CPU topology. Using CPU 0.\n";

        cpu.cpuId = topology.logicalCpus.front().cpuId;
    }

    // Windows Registry ~MHz — сообщаемая частота.
    cpu.clockGHz = envOr(
        peak::env::CPU_PCORE_CLOCK_GHZ,
        cpuClockGHz()
    );

    const int detectedFp32 =
        cpuFp32FlopsPerCycle();

    cpu.fp32FlopsPerCycle = envIntOr(
        peak::env::CPU_PCORE_FP32_FLOPS_PER_CYCLE,
        detectedFp32
    );

    // FP64/FP32 = 1/2 — модельное предположение.
    cpu.fp64FlopsPerCycle = envIntOr(
        peak::env::CPU_PCORE_FP64_FLOPS_PER_CYCLE,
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
    peakData.hybridTopologyDetected = false;
    return peakData;
}

#endif

#ifdef __linux__

[[nodiscard]] bool readIntFile(const std::filesystem::path& path, int& value) noexcept
{
    std::ifstream file(path);
    return static_cast<bool>(file >> value);
}

[[nodiscard]] int readIntelCoreTypeOnCpu(int cpuId) noexcept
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
            result = peak::defaults::CORE_TYPE_PCORE; // Intel Core / P-core
        }
        else if (coreType == 0x20) {
            result = peak::defaults::CORE_TYPE_ECORE; // Intel Atom / E-core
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

[[nodiscard]] int cpuFp32FlopsPerCycleOnCpu(int cpuId) noexcept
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

    if (coreType == peak::defaults::CORE_TYPE_PCORE) {
        // Intel Core: P-core (Raptor Cove и аналогичные).
        result = 32;
    }
    else if (coreType == peak::defaults::CORE_TYPE_ECORE) {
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

[[nodiscard]] std::vector<CpuTopologyInfo> readCpuTopology() noexcept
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
        const bool hasCoreType =
            readIntFile(topology / "core_type", info.coreType);

        const bool hasPackageId =
            readIntFile(topology / "physical_package_id", info.packageId);

        const bool hasCoreId =
            readIntFile(topology / "core_id", info.coreId);

        (void)hasCoreType;
        (void)hasPackageId;
        (void)hasCoreId;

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

[[nodiscard]] peak::CpuCorePeak detectLinuxCoreType(
    const std::vector<CpuTopologyInfo>& topology,
    int wantedCoreType,
    std::string_view cpuEnv,
    std::string_view clockEnv,
    std::string_view fp32Env,
    std::string_view fp64Env)
{
    peak::CpuCorePeak result;
    std::string bestClockSource = "unknown";
    std::set<std::pair<int, int>> physicalCores;

    double bestClock = peak::defaults::UNKNOWN_CLOCK;
    int bestCpu = peak::defaults::UNKNOWN_CPU_ID;

    for (const auto& cpu : topology) {
        if (cpu.coreType != wantedCoreType) continue;

        if (cpu.coreId >= 0) {
            physicalCores.insert({cpu.packageId, cpu.coreId});
        }

        if (bestCpu < 0 || cpu.clockGHz > bestClock) {
            bestClock = cpu.clockGHz;
            bestCpu = cpu.cpuId;
            bestClockSource = cpu.clockSource;
        }
    }

    result.coreCount = static_cast<int>(physicalCores.size());
    result.cpuId = envCpuIdOr(cpuEnv, bestCpu);

    const char* clockOverride = std::getenv(clockEnv.data());
    if (clockOverride != nullptr && *clockOverride != '\0') {
        result.clockGHz = envOr(clockEnv, bestClock);
        result.clockSource = "environment";
    } else {
        result.clockGHz = bestClock;
        result.clockSource = bestClockSource;
    }

    const int detectedFp32 = cpuFp32FlopsPerCycleOnCpu(result.cpuId);
    result.fp32FlopsPerCycle = envIntOr(fp32Env, detectedFp32);
    result.fp64FlopsPerCycle = envIntOr(fp64Env, result.fp32FlopsPerCycle / 2);

    result.peakFP32GFLOPS = result.clockGHz * static_cast<double>(result.fp32FlopsPerCycle);
    result.peakFP64GFLOPS = result.clockGHz * static_cast<double>(result.fp64FlopsPerCycle);
    result.aggregateFP32GFLOPS = result.peakFP32GFLOPS * static_cast<double>(result.coreCount);
    result.aggregateFP64GFLOPS = result.peakFP64GFLOPS * static_cast<double>(result.coreCount);

    return result;
}

[[nodiscard]] double readCpuClockGHz(int cpuId, std::string& source) noexcept
{
    source = "unknown";
    if (cpuId < 0) {
        return peak::defaults::UNKNOWN_CLOCK;
    }

    // Предпочтительный источник: максимальная частота из sysfs.
    const std::string path =
        "/sys/devices/system/cpu/cpu" + std::to_string(cpuId) +
        "/cpufreq/cpuinfo_max_freq";

    std::ifstream maxFreqFile(path);
    double kHz = 0.0;

    if (maxFreqFile >> kHz && kHz > 0.0) {
        source = "sysfs cpuinfo_max_freq";
        return kHz / 1.0e6;
    }

    // Резервный источник: текущая частота нужного CPU.
    std::ifstream cpuInfoFile("/proc/cpuinfo");
    if (!cpuInfoFile) {
        return peak::defaults::UNKNOWN_CLOCK;
    }

    std::string line;
    int currentProcessor = -1;

    while (std::getline(cpuInfoFile, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }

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
    return peak::defaults::UNKNOWN_CLOCK;
}

#endif

} // namespace detail


[[nodiscard]] GpuPeak detectGpuPeak(int device)
{
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

    int clockKHz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, device));

    GpuPeak peakData;
    peakData.smCount = properties.multiProcessorCount;
    detail::coresPerSM(
        properties.major,
        properties.minor,
        peakData.fp32PerSM,
        peakData.fp64PerSM
    );

    peakData.fp32PerSM = static_cast<int>(
        detail::envOr(env::GPU_FP32_PER_SM,
                    static_cast<double>(peakData.fp32PerSM))
    );

    peakData.fp64PerSM = static_cast<int>(
        detail::envOr(env::GPU_FP64_PER_SM,
                    static_cast<double>(peakData.fp64PerSM))
    );

    peakData.clockMHz = detail::envOr(
        env::GPU_CLOCK_MHZ,
        static_cast<double>(clockKHz) / 1000.0
    );

    // 2 операции (FMA) x МГц x SM x ядра = MFLOPS; / 1e6 = TFLOPS.
    const double base = 2.0 * peakData.clockMHz * static_cast<double>(peakData.smCount) / 1.0e6;
    peakData.peakFP32TFLOPS = base * static_cast<double>(peakData.fp32PerSM);
    peakData.peakFP64TFLOPS = base * static_cast<double>(peakData.fp64PerSM);
    
    return peakData;
}


[[nodiscard]] CpuPeak detectCpuPeak()
{
    CpuPeak peakData;

#ifdef _WIN32

    return detail::detectWindowsCpuPeak();

#elif defined(__linux__)

    const auto topology = detail::readCpuTopology();

    if (!topology.empty()) {
        peakData.pCore = detail::detectLinuxCoreType(
            topology,
            defaults::CORE_TYPE_PCORE,
            env::CPU_PCORE_CPU,
            env::CPU_PCORE_CLOCK_GHZ,
            env::CPU_PCORE_FP32_FLOPS_PER_CYCLE,
            env::CPU_PCORE_FP64_FLOPS_PER_CYCLE
        );

        peakData.eCore = detail::detectLinuxCoreType(
            topology,
            defaults::CORE_TYPE_ECORE,
            env::CPU_ECORE_CPU,
            env::CPU_ECORE_CLOCK_GHZ,
            env::CPU_ECORE_FP32_FLOPS_PER_CYCLE,
            env::CPU_ECORE_FP64_FLOPS_PER_CYCLE
        );

        peakData.hybridTopologyDetected =
            peakData.pCore.coreCount > 0 && peakData.eCore.coreCount > 0;

        if (!peakData.hybridTopologyDetected) {
            std::cerr << "Warning: CPU topology was only partially detected or could not be classified. "
                      << "P-core count: " << peakData.pCore.coreCount
                      << ", E-core count: " << peakData.eCore.coreCount << '\n';
        }

        return peakData;
    }
#endif
    std::cerr << "Warning: CPU topology was not detected. CPU core counts and aggregate CPU peak are unavailable.\n";
    return peakData;
}

} // namespace peak