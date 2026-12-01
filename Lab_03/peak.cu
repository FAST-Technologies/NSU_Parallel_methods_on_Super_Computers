/**
 * @file peak.cu
 * @brief Определение теоретической пиковой производительности.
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

/** @brief Положительное число из переменной окружения либо fallback. */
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
 * CUDA Runtime не сообщает эти числа, они берутся из описаний архитектур NVIDIA.
 * Для неизвестной архитектуры остаются нули.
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

/** @brief Максимальная (Linux) или базовая (Windows) частота CPU в ГГц. */
double cpuClockGHz()
{
#ifdef _WIN32
    DWORD mhz = 0;
    DWORD size = sizeof(mhz);
    if (RegGetValueA(HKEY_LOCAL_MACHINE,
                     "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                     "~MHz", RRF_RT_REG_DWORD, nullptr, &mhz, &size) == ERROR_SUCCESS) {
        return mhz / 1000.0;
    }
    return 0.0;
#else
    std::ifstream maxFreq("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq");
    double khz = 0.0;
    if (maxFreq >> khz) {
        return khz / 1.0e6;
    }
    // WSL и часть виртуальных машин: доступна только текущая частота.
    std::ifstream info("/proc/cpuinfo");
    std::string line;
    while (std::getline(info, line)) {
        if (line.rfind("cpu MHz", 0) == 0) {
            const auto colon = line.find(':');
            if (colon != std::string::npos) {
                return std::atof(line.c_str() + colon + 1) / 1000.0;
            }
        }
    }
    return 0.0;
#endif
}

/**
 * @brief FP32-операций за такт на ядро по набору SIMD-инструкций.
 *
 * Оценка предполагает два векторных FMA-устройства на ядро.
 */
int cpuFp32FlopsPerCycle()
{
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, 1, 0);
    const bool fma = (regs[2] & (1 << 12)) != 0;
    const bool avx = (regs[2] & (1 << 28)) != 0;
    __cpuidex(regs, 7, 0);
    const bool avx2 = (regs[1] & (1 << 5)) != 0;
    const bool avx512 = (regs[1] & (1 << 16)) != 0;
#elif defined(__x86_64__) || defined(__i386__)
    const bool fma = __builtin_cpu_supports("fma");
    const bool avx = __builtin_cpu_supports("avx");
    const bool avx2 = __builtin_cpu_supports("avx2");
    const bool avx512 = __builtin_cpu_supports("avx512f");
#else
    return 0;
#endif
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
    if (avx512) return 64;
    if (avx2 && fma) return 32;
    if (avx) return 16;
    return 8;
#endif
}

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
double readCpuMaxClockGHz(int cpuId)
{
#ifdef __linux__
    const std::string path =
        "/sys/devices/system/cpu/cpu" + std::to_string(cpuId) +
        "/cpufreq/cpuinfo_max_freq";

    std::ifstream file(path);
    double kHz = 0.0;

    if (file >> kHz && kHz > 0.0) {
        return kHz / 1.0e6;
    }
#endif

    return 0.0;
}

#ifdef __linux__

struct CpuTopologyInfo {
    int cpuId = -1;
    int coreType = 0; // 1 = Atom/E-core, 2 = Core/P-core
    int packageId = 0;
    int coreId = -1;
    double clockGHz = 0.0;
};

bool readIntFile(const std::filesystem::path& path, int& value)
{
    std::ifstream file(path);
    return static_cast<bool>(file >> value);
}

#ifdef __linux__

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

        info.clockGHz = readCpuMaxClockGHz(info.cpuId);

        // Если sysfs не предоставил тип, пробуем Intel CPUID leaf 0x1A.
        if (info.coreType == 0) {
            info.coreType = readIntelCoreTypeOnCpu(info.cpuId);
        }

        result.push_back(info);
    }

    return result;
}

CpuCorePeak detectLinuxCoreType(
    const std::vector<CpuTopologyInfo>& topology,
    int wantedCoreType,
    const char* cpuEnv,
    const char* clockEnv,
    const char* fp32Env,
    const char* fp64Env)
{
    CpuCorePeak result;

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
        }
    }

    result.coreCount = static_cast<int>(physicalCores.size());
    result.cpuId = envCpuIdOr(cpuEnv, bestCpu);
    result.clockGHz = envOr(clockEnv, readCpuMaxClockGHz(result.cpuId));

    const int detectedFp32 = cpuFp32FlopsPerCycle();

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

CpuPeak detectCpuPeak()
{
    CpuPeak peak;

#ifdef __linux__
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
