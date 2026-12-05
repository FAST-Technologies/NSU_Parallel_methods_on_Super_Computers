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
 * @version 3.1.
 */

#pragma once

#include <string>

/** @brief Исходные данные и пик GPU для выбранной точности. */
struct GpuPeak {
    int smCount = 0;          ///< Число потоковых мультипроцессоров (SM).
    int fp32PerSM = 0;        ///< FP32-ядер в одном SM (0 — неизвестно).
    int fp64PerSM = 0;        ///< FP64-ядер в одном SM (0 — неизвестно).
    double clockMHz = 0.0;    ///< Частота из CUDA Runtime, МГц; не гарантированная boost-частота.
    double peakFP32TFLOPS = 0.0; ///< Теоретический пик FP32, TFLOPS (0 — неизвестно).
    double peakFP64TFLOPS = 0.0; ///< Теоретический пик FP64, TFLOPS (0 — неизвестно).
};

/** @brief Пик одного типа ядер CPU.
 *
 * @details Linux: P-core или E-core.
 *          Windows: группа одинаковых ядер процессора.
 */
struct CpuCorePeak {
    int coreCount = 0; ///< Число физических ядер данного типа (SMT не удваивает).
    std::string clockSource = "unknown";

    /// Логический CPU, на который закрепляется однопоточный benchmark; -1 — неизвестен.
    int cpuId = -1;

    double clockGHz = 0.0; ///< Максимальная частота ядра, ГГц (0 — неизвестна).

    int fp32FlopsPerCycle = 0; ///< FP32 FLOP за такт на ядро (оценка по SIMD или env).
    int fp64FlopsPerCycle = 0; ///< FP64 FLOP за такт на ядро (по умолчанию FP32/2 — модель).

    /// Пик одного физического ядра, GFLOPS.
    double peakFP32GFLOPS = 0.0;
    double peakFP64GFLOPS = 0.0; ///< Пик одного физического ядра FP64, GFLOPS.

    /// Суммарный пик всех ядер данного типа, GFLOPS.
    double aggregateFP32GFLOPS = 0.0;
    double aggregateFP64GFLOPS = 0.0; ///< Суммарный пик FP64, GFLOPS.
};

/** @brief Сводная информация о пиковой производительности CPU. */
struct CpuPeak {
    CpuCorePeak pCore; ///< Производительные ядра (Linux: P-cores; Windows: основные ядра CPU).
    CpuCorePeak eCore; ///< Энергоэффективные ядра (Linux: E-cores; Windows: не используется).

    bool hybridTopologyDetected = false; ///< true, если обнаружены оба типа ядер.
};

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
GpuPeak detectGpuPeak(int device);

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
CpuPeak detectCpuPeak();