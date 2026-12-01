/**
 * @file peak.cu
 * @brief Определение теоретической пиковой производительности.
 */

#include "peak.hpp"

#include "config.hpp"
#include "cuda_utils.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <type_traits>

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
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
    int flops = cpuFp32FlopsPerCycle();
    if (std::is_same_v<BASE_TYPE, double>) {
        flops /= 2;
    }
    peak.flopsPerCycle = static_cast<int>(envOr("LAB_CPU_FLOPS_PER_CYCLE", flops));
    peak.clockGHz = envOr("LAB_CPU_CLOCK_GHZ", cpuClockGHz());
    peak.peakGFLOPS = peak.clockGHz * peak.flopsPerCycle;
    return peak;
}
