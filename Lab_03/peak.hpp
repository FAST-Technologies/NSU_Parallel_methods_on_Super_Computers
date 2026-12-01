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
 *          LAB_GPU_FP32_PER_SM, LAB_GPU_FP64_PER_SM,
 *          LAB_CPU_CLOCK_GHZ, LAB_CPU_PCORE_CLOCK_GHZ,
 *          LAB_CPU_PCORE_FP32_FLOPS_PER_CYCLE, LAB_CPU_PCORE_FP64_FLOPS_PER_CYCLE,
 *          LAB_CPU_ECORE_CLOCK_GHZ, LAB_CPU_ECORE_FP32_FLOPS_PER_CYCLE, LAB_CPU_ECORE_FP64_FLOPS_PER_CYCLE.
 */

#pragma once

/** @brief Исходные данные и пик GPU для выбранной точности. */
struct GpuPeak {
    int smCount = 0;          ///< Число потоковых мультипроцессоров.
    int fp32PerSM = 0;        ///< FP32-ядер в одном SM.
    int fp64PerSM = 0;        ///< FP64-ядер в одном SM.
    double clockMHz = 0.0;    ///< Частота, сообщённая CUDA Runtime, не гарантированная boost-частота..
    double peakFP32TFLOPS = 0.0;
    double peakFP64TFLOPS = 0.0;
};

struct CpuCorePeak {
    int coreCount = 0;

    // Логический CPU, на который закрепляется однопоточный benchmark.
    int cpuId = -1;

    double clockGHz = 0.0;

    int fp32FlopsPerCycle = 0;
    int fp64FlopsPerCycle = 0;

    // Пик одного физического ядра.
    double peakFP32GFLOPS = 0.0;
    double peakFP64GFLOPS = 0.0;

    // Суммарный пик ядер данного типа.
    double aggregateFP32GFLOPS = 0.0;
    double aggregateFP64GFLOPS = 0.0;
};

struct CpuPeak {
    CpuCorePeak pCore;
    CpuCorePeak eCore;

    bool hybridTopologyDetected = false;
};

GpuPeak detectGpuPeak(int device);
CpuPeak detectCpuPeak();