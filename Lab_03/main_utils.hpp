/**
 * @file main_utils.hpp
 * @brief Вспомогательные функции точки входа бенчмарка CUDA.
 *
 * @details Содержит функции разбора аргументов командной строки,
 *          настройки CPU-бенчмарка, вывода метрик и выполнения
 *          измерений отдельных тестовых случаев.
 *
 * @author F.A.S.T. DEVELOPMENT aka Ямщиков Владимир, группа 26162.
 * @date 02.12.2026.
 * @version 3.1.
 */

#pragma once

#include "benchmark.hpp"

#include <string_view>
#include <vector>

namespace main_detail {

/**
 * @brief Преобразует строку в положительное целое число.
 *
 * @param text Исходная строка.
 * @param[out] value Переменная для сохранения результата.
 * @return true, если строка целиком содержит корректное положительное число.
 */
bool parsePositiveInt(std::string_view text, int& value);

/**
 * @brief Выводит справку по использованию программы.
 *
 * @param executable Имя исполняемого файла.
 */
void printUsage(const char* executable);

/**
 * @brief Выводит предупреждение.
 *
 * @param warnString Строка предупреждения.
 */
void printWarning(const char* warnString);

/**
 * @brief Разбирает аргументы командной строки.
 *
 * @param argc Количество аргументов.
 * @param argv Массив аргументов.
 * @param[out] matrixSizes Набор размеров матриц для запуска.
 * @param[out] singleRun Признак одиночного режима.
 * @param[out] blockSize Выбранный размер CUDA-блока.
 * @return true, если аргументы корректны и запуск можно продолжать.
 */
bool parseArguments(
    int argc,
    char** argv,
    std::vector<int>& matrixSizes,
    bool& singleRun,
    int& blockSize
);

/**
 * @brief Предел N для CPU-замера с учётом LAB_CPU_MAX_N.
 *
 * @return Максимальный N; 0 — CPU-замер отключён.
 * @throws std::invalid_argument при некорректном значении переменной.
 */
int cpuBaselineMaxN();

/**
 * @brief Печатает значение метрики или N/A.
 *
 * @param label Подпись перед значением.
 * @param value Значение метрики (<= 0 считается неопределённым).
 * @param unit Единица измерения, добавляемая к значению.
 */
void printMetric(const char* label, double value, const char* unit);

/**
 * @brief Выполняет прогрев и измерения одного случая.
 *
 * @details NUM_WARMUP прогревочных запусков не включаются в статистику;
 *          далее NUM_REPEATS измерений, по которым считаются медианы
 *          стадий и минимум Total. Корректность проверяется после
 *          последнего измерительного запуска: полным сравнением
 *          с CPU-эталоном (если он есть) либо verifySampled.
 *          Ошибка не прерывает программу, а записывается в result.status
 *          (OUT_OF_MEMORY / ERROR / VERIFY_FAILED).
 *
 * @param algorithm Алгоритм умножения.
 * @param strategy Стратегия памяти.
 * @param A Входная матрица A.
 * @param B Входная матрица B.
 * @param[out] C Буфер результата (обнуляется перед каждым запуском).
 * @param reference CPU-эталон; пустой — использовать verifySampled.
 * @param N Размер матриц.
 * @param[out] result Заполняемая структура результата.
 * @return false, если после ошибки GPU-контекст непригоден для работы.
 */
bool measureCase(
    Algorithm algorithm,
    MemoryStrategy strategy,
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    std::vector<BASE_TYPE>& C,
    const std::vector<BASE_TYPE>& reference,
    int N,
    BenchmarkResult& result
);

} // namespace main_detail