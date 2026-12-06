/**
 * @file matrix_kernels.hpp
 * @brief Объявления CUDA-ядер и функций работы с матрицами.
 *
 * @details Три GPU-алгоритма умножения (наивный, блочный со статической
 *          и с динамической shared memory) и CPU-функции инициализации,
 *          эталонного умножения и проверки результатов. Матрицы хранятся
 *          в row-major формате: элемент (i, j) имеет индекс i * N + j.
 *
 * @author F.A.S.T. DEVELOPMENT aka Ямщиков Владимир, группа 26162.
 * @date 02.12.2026.
 * @version 3.1.
 */

#pragma once

#include "config.hpp"

#include <vector>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <algorithm>
#include <cstdint>

#ifdef __CUDACC__
#include <cuda_runtime.h>

/**
 * @brief Наивное умножение матриц с использованием глобальной памяти GPU.
 *
 * @details Каждый CUDA-поток вычисляет один элемент результирующей матрицы:
 *          C[i, j] = sum_k A[i, k] * B[k, j], k = 0..N-1.
 *          Все обращения к A и B идут напрямую в глобальную память;
 *          повторного использования данных между потоками нет.
 *
 * @param A Указатель на матрицу A размером rows x N в глобальной памяти GPU.
 * @param B Указатель на матрицу B размером N x N в глобальной памяти GPU.
 * @param C Указатель на результирующую матрицу C размером rows x N.
 * @param N Размер стороны квадратной матрицы B и количество столбцов A.
 * @param rows Количество строк матрицы A, обрабатываемых текущим запуском.
 *
 * @note При потоковом выполнении A и C могут представлять отдельные
 *       фрагменты исходных матриц. Доступ к B[k * N + col] коалесцируется
 *       внутри варпа (col меняется с threadIdx.x); A[i * N + k] — общий
 *       для потоков одной строки.
 */
__global__ void matrixMultNaive(
    const BASE_TYPE* A,
    const BASE_TYPE* B,
    BASE_TYPE* C,
    int N,
    int rows
);

/**
 * @brief Блочное умножение матриц с использованием динамической shared memory.
 *
 * @details Матрицы разбиваются на тайлы размером BLOCK_SIZE x BLOCK_SIZE.
 *          Потоки блока кооперативно загружают фрагменты матриц A и B
 *          в разделяемую память, синхронизируются и выполняют вычисления
 *          с повторным использованием загруженных данных: каждый элемент
 *          тайла читается из глобальной памяти один раз на BLOCK_SIZE
 *          использований.
 *
 *          Размер динамической разделяемой памяти задаётся при запуске ядра
 *          и должен равняться 2 * BLOCK_SIZE^2 * sizeof(BASE_TYPE).
 *
 * @param A Указатель на матрицу A размером rows x N в глобальной памяти GPU.
 * @param B Указатель на матрицу B размером N x N в глобальной памяти GPU.
 * @param C Указатель на результирующую матрицу C размером rows x N.
 * @param N Размер стороны квадратной матрицы B.
 * @param rows Количество обрабатываемых строк матрицы A.
 *
 * @note Размер CUDA-блока при запуске должен быть квадратным
 *       (blockDim.x == blockDim.y); сторона блока играет роль тайла.
 *       extern __shared__ массив делится на два тайла: shared_A и
 *       shared_B со смещением tileSize^2. Сторона тайла берётся из
 *       blockDim.x, поэтому блок обязан быть квадратным. Граничные
 *       элементы заполняются нулями (zero-padding).
 */
__global__ void matrixMultTiledDynamic(
    const BASE_TYPE* A,
    const BASE_TYPE* B,
    BASE_TYPE* C,
    int N,
    int rows
);

/**
 * @brief Блочное умножение матриц с использованием статической shared memory.
 *
 * @details Каждый CUDA-блок вычисляет тайл результирующей матрицы.
 *          Потоки совместно загружают соответствующие фрагменты матриц A и B
 *          в статически выделенную разделяемую память.
 *
 *          После синхронизации потоков выполняется вычисление частичных сумм.
 *          Для обработки матриц, размеры которых не кратны размеру тайла,
 *          используются проверки границ и заполнение недопустимых элементов
 *          нулевыми значениями (zero-padding не меняет результат).
 *
 * @tparam Tile Размер стороны тайла и соответствующего двумерного блока.
 *
 * @param A Указатель на матрицу A размером rows x N в глобальной памяти GPU.
 * @param B Указатель на матрицу B размером N x N в глобальной памяти GPU.
 * @param C Указатель на результирующую матрицу C размером rows x N.
 * @param N Размер стороны квадратной матрицы B.
 * @param rows Количество обрабатываемых строк матрицы A.
 *
 * @note Размер CUDA-блока при запуске должен соответствовать Tile x Tile.
 *       Два барьера на итерацию: первый — после загрузки тайла, второй —
 *       перед перезаписью, чтобы ни один поток не начал новую загрузку,
 *       пока другие читают прежний тайл.
 */
template <int Tile>
__global__ void matrixMultTiledStaticTpl(
    const BASE_TYPE* A,
    const BASE_TYPE* B,
    BASE_TYPE* C,
    int N,
    int rows
) {
    static_assert(Tile > 0, "Tile must be positive");

    __shared__ BASE_TYPE shared_A[Tile][Tile];
    __shared__ BASE_TYPE shared_B[Tile][Tile];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int col = blockIdx.x * Tile + tx;
    const int localRow = blockIdx.y * Tile + ty;

    BASE_TYPE sum = BASE_TYPE{0};

    const int numTiles = (N + Tile - 1) / Tile;

    for (int tile = 0; tile < numTiles; ++tile) {
        const int aCol = tile * Tile + tx;
        const int bRow = tile * Tile + ty;

        // Загрузка тайла матрицы A.
        if (localRow < rows && aCol < N) {
            shared_A[ty][tx] = A[localRow * N + aCol];
        } else {
            shared_A[ty][tx] = BASE_TYPE{0};
        }

        // Загрузка тайла матрицы B.
        if (bRow < N && col < N) {
            shared_B[ty][tx] = B[bRow * N + col];
        } else {
            shared_B[ty][tx] = BASE_TYPE{0};
        }

        __syncthreads();

        // Вычисление частичной суммы.
        #pragma unroll
        for (int k = 0; k < Tile; ++k) {
            sum += shared_A[ty][k] * shared_B[k][tx];
        }

        // Все потоки должны закончить чтение до перезаписи тайла.
        __syncthreads();
    }

    if (localRow < rows && col < N) {
        C[localRow * N + col] = sum;
    }
}

#endif // __CUDACC__

/**
 * @brief Инициализирует матрицу случайными значениями.
 *
 * @param[out] mat Вектор, представляющий матрицу размером N x N.
 * @param N Размер стороны квадратной матрицы.
 *
 * @throws std::invalid_argument если N <= 0.
 *
 * @note После выполнения функция содержит N * N элементов. Значения
 *       генерируются в диапазоне [-5, 5]; начальное состояние
 *       генератора задаётся вызывающей стороной (srand в main), при несоответствии размера вектора N * N
 *       выполняется resize. Генератор — стандартный rand(), seed
 *       задаётся вызывающей стороной.
 */
void initMatrix(std::vector<BASE_TYPE>& mat, int N);

/**
 * @brief Проверяет корректность результата умножения матриц.
 *
 * @details Сравнивает вычисленную матрицу с эталонной по единому
 *          абсолютному допуску, масштабируемому по RMS эталона и sqrt(N)
 *          (см. verificationTolerance). Дополнительно проверяются размеры
 *          матриц и конечность всех значений.
 *
 * @param result Результирующая матрица, полученная GPU-алгоритмом.
 * @param reference Эталонная матрица для сравнения.
 * @param N Размер стороны квадратных матриц.
 *
 * @note Два прохода: первый проверяет конечность и накапливает RMS
 *       эталона, второй сравнивает с допуском verificationTolerance.
 *       О первом несовпадении сообщается в stderr.
 *
 * @return true, если проверка всех элементов пройдена;
 *         false, если обнаружено отклонение за пределами допуска.
 */
bool verifyResult(
    const std::vector<BASE_TYPE>& result,
    const std::vector<BASE_TYPE>& reference,
    int N
);

/**
 * @brief Проверяет результат по выборке элементов с независимым CPU-эталоном.
 *
 * @details Эталонные значения выбранных элементов вычисляются на CPU
 *          с накоплением в double. Проверяются четыре угла матрицы,
 *          детерминированная псевдослучайная выборка элементов, отсутствие
 *          NaN и Inf во всём результирующем массиве, а также полные строки
 *          на границах чанков потоковых стратегий (verifyRows).
 *
 * @note Точки проверки: четыре угла матрицы (ловят ошибки индексации)
 *       плюс детерминированная псевдослучайная выборка на LCG с
 *       константами из Numerical Recipes — воспроизводима между запусками.
 *       Допуск считается по RMS выборки. В конце вызывается verifyRows
 *       для полных строк на границах чанков.
 *
 * @param result Результат GPU-умножения.
 * @param A Исходная матрица A.
 * @param B Исходная матрица B.
 * @param N Размер стороны матриц.
 * @param samples Количество дополнительных проверяемых элементов.
 * @return true, если проверка пройдена.
 */
bool verifySampled(
    const std::vector<BASE_TYPE>& result,
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    int N,
    int samples = 512
);

/**
 * @brief Выполняет последовательное умножение матриц на CPU.
 *
 * @details Используется для получения эталонного результата,
 *          с которым сравниваются результаты GPU-вычислений.
 *          Накопление суммы выполняется в double независимо от BASE_TYPE.
 *
 * @note Порядок циклов i-j-k, накопление в double. Доступ к B идёт
 *       по столбцам (не кэш-оптимально) — приемлемо для эталона,
 *       который считается только при N <= 1024.
 *
 * @param A Исходная матрица A размером N x N.
 * @param B Исходная матрица B размером N x N.
 * @param[out] C Вектор для записи результата умножения размером N x N.
 * @param N Размер стороны квадратных матриц.
 *
 * @throws std::invalid_argument если N <= 0 или размеры A/B не равны N * N.
 */
void computeCPU(
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    std::vector<BASE_TYPE>& C,
    int N
);

namespace detail {

/** @brief Машинный эпсилон BASE_TYPE (FLT_EPSILON / DBL_EPSILON). */
constexpr double kMachineEpsilon =
    std::is_same_v<BASE_TYPE, float>
        ? 1.1920928955078125e-7
        : 2.2204460492503131e-16;

/** @brief Эмпирический запас к теоретической оценке погрешности. */
constexpr double kToleranceSafetyFactor = 8.0;

/**
 * @brief Абсолютный допуск сравнения результата с эталоном.
 *
 * @details tol = 8 * eps * sqrt(N) * max(RMS, 1).
 *          Погрешность скалярного произведения длины N растёт примерно
 *          как eps * sqrt(N) * масштаб значений; RMS эталона задаёт
 *          масштаб, max(..., 1) защищает от вырожденных (нулевых) матриц,
 *          множитель 8 покрывает различия порядков суммирования
 *          (GPU FMA, блочные схемы, cuBLAS).
 *
 * @param referenceRms Среднеквадратичное значение эталонной матрицы.
 * @param N Длина скалярного произведения (размер матрицы).
 * @return Абсолютный допуск для поэлементного сравнения.
 */
double verificationTolerance(double referenceRms, int N);

/**
 * @brief Проверяет полные строки результата: первую, среднюю, последнюю
 *        и границы чанков потоковых стратегий.
 *
 * @details Эталон строки считается в double по схеме строка A x B с проходом
 *          по строкам B (последовательный доступ), O(N^2) на строку.
 *          Границы чанков вычисляются по NUM_STREAMS так же, как
 *          в runStreaming.
 *
 * @param result Результат GPU-умножения.
 * @param A Исходная матрица A.
 * @param B Исходная матрица B.
 * @param N Размер стороны матриц.
 * @return true, если все проверенные строки укладываются в допуск.
 */
bool verifyRows(
    const std::vector<BASE_TYPE>& result,
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    int N
);

} // namespace detail