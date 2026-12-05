/**
 * @file config.hpp
 * @brief Общая конфигурация лабораторной работы №3.
 *
 * @details Содержит настройки точности вычислений, размеров CUDA-блоков
 *          и параметров проведения бенчмаркинга.
 *
 * @author F.A.S.T. DEVELOPMENT aka Ямщиков Владимир, группа 26162.
 * @date 02.12.2026.
 * @version 3.1.
 */

#pragma once

#include <cstddef>

/**
 * @brief Базовый тип элементов матриц.
 *
 * @details Тип определяется параметром MATRIX_USE_DOUBLE,
 *          передаваемым при конфигурации проекта через CMake:
 *          - MATRIX_USE_DOUBLE=0 — float;
 *          - MATRIX_USE_DOUBLE=1 — double.
 *
 *          Один и тот же тип используется CPU- и GPU-реализациями
 *          умножения матриц.
 */
#if defined(MATRIX_USE_DOUBLE) && MATRIX_USE_DOUBLE
using BASE_TYPE = double;
#else
using BASE_TYPE = float;
#endif

/**
 * @brief Размер стороны тайла по умолчанию.
 *
 * @details Переопределяется определением MATRIX_TILE_SIZE при конфигурации
 *          проекта через CMake. Значение по умолчанию — 32 (блок 32x32,
 *          1024 потока — максимум для большинства архитектур).
 */
#ifndef MATRIX_TILE_SIZE
#define MATRIX_TILE_SIZE 32
#endif

/**
 * @brief Размер стороны тайла CUDA-блока.
 *
 * @details Определяет размеры двумерного блока потоков TILE_SIZE x TILE_SIZE
 *          и соответствующих тайлов shared memory.
 *
 * @note Для проведения экспериментов можно использовать значения 16 или 32,
 *       если они поддерживаются выбранной реализацией CUDA-ядер.
 */
inline constexpr int TILE_SIZE = MATRIX_TILE_SIZE;

static_assert(
    TILE_SIZE > 0 && TILE_SIZE * TILE_SIZE <= 1024,
    "Invalid TILE_SIZE: CUDA block must contain 1..1024 threads"
);

/**
 * @brief Количество CUDA streams в потоковом бенчмарке.
 *
 * @note Используется также verifyRows() для проверки строк на границах
 *       чанков потоковых стратегий.
 */
inline constexpr int NUM_STREAMS = 4;

/**
 * @brief Порядок постановки операций в потоковых стратегиях.
 *
 * @details true — breadth-first: сначала H2D всех чанков, затем все ядра,
 *          затем все D2H. false — depth-first: для каждого stream подряд
 *          H2D -> ядро -> D2H. На Linux с Hyper-Q оба порядка обычно
 *          равноценны; на Windows (WDDM) depth-first заставляет H2D
 *          следующего чанка ждать ядро предыдущего.
 */
inline constexpr bool STREAMS_BREADTH_FIRST = true;

/**
 * @brief Количество повторных измерений каждого тестового случая.
 */
inline constexpr int NUM_REPEATS = 5;

/**
 * @brief Количество предварительных запусков для прогрева GPU.
 *
 * @details Прогрев выполняется перед серией измерений для уменьшения
 *          влияния первоначальных накладных расходов запуска.
 */
inline constexpr int NUM_WARMUP = 1;

/**
 * @brief Набор размеров квадратных матриц для бенчмаркинга.
 *
 * @details Каждый элемент задаёт размер матриц A, B и C:
 *          A(N x N), B(N x N), C(N x N).
 *
 * @note Память на одну матрицу: N^2 * sizeof(BASE_TYPE).
 *       Например, N = 8192, double — 512 МиБ на матрицу.
 */
inline constexpr int MATRIX_SIZES[] = {
    256, 512, 1024, 2048, 4096, 8192
};

/**
 * @brief Количество размеров матриц в MATRIX_SIZES.
 */
inline constexpr std::size_t NUM_MATRIX_SIZES =
    sizeof(MATRIX_SIZES) / sizeof(MATRIX_SIZES[0]);
