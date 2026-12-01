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
 *          LAB_GPU_CLOCK_MHZ, LAB_GPU_FP32_PER_SM, LAB_GPU_FP64_PER_SM,
 *          LAB_CPU_CLOCK_GHZ, LAB_CPU_FLOPS_PER_CYCLE.
 */

#pragma once

/** @brief Исходные данные и пик GPU для выбранной точности. */
struct GpuPeak {
    int smCount = 0;          ///< Число потоковых мультипроцессоров.
    int fp32PerSM = 0;        ///< FP32-ядер в одном SM.
    int fp64PerSM = 0;        ///< FP64-ядер в одном SM.
    double clockMHz = 0.0;    ///< Частота GPU по данным CUDA Runtime.
    double peakFP32TFLOPS = 0.0;
    double peakFP64TFLOPS = 0.0;
};

/**
 * @brief Пик одного ядра CPU (эталон CPU в этой работе однопоточный).
 */
struct CpuPeak {
    double clockGHz = 0.0;
    int flopsPerCycle = 0;    ///< Для точности BASE_TYPE.
    double peakGFLOPS = 0.0;
};

GpuPeak detectGpuPeak(int device);
CpuPeak detectCpuPeak();