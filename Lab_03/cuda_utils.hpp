/**
 * @file cuda_utils.hpp
 * @brief Обработка ошибок CUDA / cuBLAS и RAII-обёртки над ресурсами.
 *
 * @details Ошибки не завершают программу из места возникновения, а передаются
 *          исключением CudaError вызывающей стороне. Ресурсы освобождаются
 *          деструкторами, поэтому ошибка в середине эксперимента не приводит
 *          к утечкам и не мешает следующим экспериментам.
 *
 *          Состав модуля:
 *          - CudaError — исключение с признаком нехватки памяти;
 *          - CUDA_CHECK — проверка синхронных кодов cudaError_t;
 *          - cudaWarn — безопасная диагностика для деструкторов;
 *          - CudaBuffer — типизированный буфер device / pinned / managed памяти;
 *          - CudaEvent, CudaStream — RAII-обёртки событий и потоков.
 *
 * @author F.A.S.T. DEVELOPMENT aka Ямщиков Владимир, группа 26162.
 * @date 02.12.2026.
 * @version 3.1.
 */

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>

/**
 * @brief Ошибка вызова CUDA Runtime или cuBLAS.
 *
 * @details Формируется макросами CUDA_CHECK и CUBLAS_CHECK. Признак
 *          outOfMemory позволяет вызывающей стороне отличить нехватку
 *          памяти (ожидаемый исход для больших матриц) от прочих ошибок
 *          и записать в отчёт статус OUT_OF_MEMORY вместо ERROR.
 */
class CudaError : public std::runtime_error {
public:
    /**
     * @brief Конструктор CUDA ошибки: cоздаёт исключение с описанием ошибки.
     * @param what Готовое сообщение: имя ошибки, вызов, файл и строка.
     * @param outOfMemory true, если причина — нехватка памяти.
     */
    CudaError(const std::string& what, bool outOfMemory)
        : std::runtime_error(what), outOfMemory_(outOfMemory) {}

    /** @return true, если причина ошибки - нехватка памяти. */
    bool outOfMemory() const noexcept { return outOfMemory_; }

private:
    bool outOfMemory_; ///< cudaErrorMemoryAllocation / CUBLAS_STATUS_ALLOC_FAILED.
};

/**
 * @brief Макрос для проверки кода возврата функции CUDA Runtime API.
 *
 * @details Выполняет переданный вызов и проверяет полученный код cudaError_t.
 *          При ошибке бросает CudaError с именем и описанием ошибки, текстом
 *          вызова, именем исходного файла и номером строки. Код
 *          cudaErrorMemoryAllocation дополнительно помечается признаком
 *          outOfMemory. Программа из места вызова не завершается: решение
 *          о продолжении принимает вызывающая сторона (см. measureCase()).
 *
 * @param call Вызов функции CUDA Runtime API, возвращающей cudaError_t.
 *
 * @throws CudaError если вызов вернул код, отличный от cudaSuccess.
 *
 * @note Макрос проверяет только синхронный код возврата. Ошибки
 *       асинхронного выполнения ядер проявляются позже — при синхронизации
 *       (cudaDeviceSynchronize / cudaStreamSynchronize / cudaEventSynchronize)
 *       либо в cudaGetLastError после запуска ядра.
 *
 * @hideinitializer
 */
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        const cudaError_t err_ = (call);                                      \
        if (err_ != cudaSuccess) {                                            \
            throw CudaError(                                                  \
                std::string(cudaGetErrorName(err_)) + ": " +                  \
                    cudaGetErrorString(err_) + " [" + #call + "] at " +       \
                    __FILE__ + ":" + std::to_string(__LINE__),                \
                err_ == cudaErrorMemoryAllocation);                           \
        }                                                                     \
    } while (0)

/**
 * @brief Проверка кода CUDA в деструкторах: исключения запрещены, только сообщение.
 *
 * @param err Код возврата освобождающей функции CUDA.
 * @param action Имя выполнявшегося действия (для текста предупреждения).
 *
 * @note noexcept: вызывается из деструкторов RAII-обёрток, в том числе
 *       при раскрутке стека после другого исключения.
 */
inline void cudaWarn(cudaError_t err, const char* action) noexcept
{
    if (err != cudaSuccess) {
        std::cerr << "Warning: " << action << " failed: "
                  << cudaGetErrorString(err) << '\n';
    }
}

/** @brief Вид выделяемой памяти. */
enum class MemoryKind {
    Device,     ///< Глобальная память устройства (GPU): cudaMalloc / cudaFree.
    PinnedHost, ///< Закреплённая (page-locked) память хоста (CPU): cudaMallocHost / cudaFreeHost.
    Managed     ///< Управляемая (Unified) память с автоматической миграцией: cudaMallocManaged / cudaFree.
};

/**
 * @brief Буфер CUDA, освобождаемый автоматически.
 *
 * @tparam T Тип элемента буфера (в бенчмарке — BASE_TYPE).
 * @tparam Kind Вид памяти: Device, PinnedHost или Managed.
 *
 * @details Владение уникальное: копирование запрещено. Повторный allocate()
 *          сначала освобождает прежний буфер. Деструктор не бросает
 *          исключений — при ошибке освобождения выводится предупреждение.
 *
 * @code{.cpp}
 * CudaBuffer<BASE_TYPE, MemoryKind::Device> d_A;
 * d_A.allocate(static_cast<std::size_t>(N) * N);
 * CUDA_CHECK(cudaMemcpy(d_A.get(), h_A, bytes, cudaMemcpyHostToDevice));
 * // cudaFree выполнится автоматически при выходе из области видимости.
 * @endcode
 */
template <typename T, MemoryKind Kind>
class CudaBuffer {
public:
    CudaBuffer() = default;
    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    /** @brief Освобождает буфер (без исключений). */
    ~CudaBuffer() { release(); }

    /**
     * @brief Выделяет буфер под заданное количество элементов типа T.
     *
     * @param elements Количество элементов типа T; объём в байтах = elements * sizeof(T).
     *
     * @throws CudaError при ошибке выделения (в т.ч. нехватка памяти).
     *
     * @note Прежний буфер освобождается до нового выделения.
     */
    void allocate(std::size_t elements)
    {
        release();
        const std::size_t bytes = elements * sizeof(T);
        if constexpr (Kind == MemoryKind::Device) {
            CUDA_CHECK(cudaMalloc(&ptr_, bytes));
        } else if constexpr (Kind == MemoryKind::PinnedHost) {
            CUDA_CHECK(cudaMallocHost(&ptr_, bytes));
        } else {
            CUDA_CHECK(cudaMallocManaged(&ptr_, bytes));
        }
    }

    /** @return Сырой указатель на буфер (nullptr, если не выделен). */
    T* get() const noexcept { return ptr_; }

    /** @brief Досрочно освобождает буфер (без исключений). */
    void reset() noexcept { release(); }

private:
    /**
     * @brief Освобождает буфер соответствующей функцией CUDA.
     * @note cudaFree корректен и для Device, и для Managed памяти;
     *       PinnedHost освобождается через cudaFreeHost.
     */
    void release() noexcept
    {
        if (ptr_ == nullptr) {
            return;
        }
        if constexpr (Kind == MemoryKind::PinnedHost) {
            cudaWarn(cudaFreeHost(ptr_), "cudaFreeHost");
        } else {
            cudaWarn(cudaFree(ptr_), "cudaFree");
        }
        ptr_ = nullptr;
    }

    T* ptr_ = nullptr; ///< Указатель на выделенную память; nullptr — буфер пуст.
};

/**
 * @brief CUDA-событие, уничтожаемое автоматически.
 *
 * @details Используется для измерения времени операций на GPU
 *          (cudaEventRecord + cudaEventElapsedTime).
 */
class CudaEvent {
public:
    /** @brief Создаёт событие. @throws CudaError при ошибке cudaEventCreate. */
    CudaEvent() { CUDA_CHECK(cudaEventCreate(&event_)); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    /** @brief Уничтожает событие; при ошибке — только предупреждение. */
    ~CudaEvent() { cudaWarn(cudaEventDestroy(event_), "cudaEventDestroy"); }

    /** @return Дескриптор cudaEvent_t для передачи в CUDA Runtime API. */
    cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_{}; ///< Дескриптор события CUDA.
};

/**
 * @brief Неблокирующий CUDA stream, уничтожаемый автоматически.
 *
 * @details Создаётся с флагом cudaStreamNonBlocking: поток не синхронизируется
 *          с legacy default stream (нулевым потоком), что позволяет
 *          независимым потокам выполняться параллельно.
 */
class CudaStream {
public:
    /** @brief Создаёт поток. @throws CudaError при ошибке создания. */
    CudaStream()
    {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    /** @brief Уничтожает поток; при ошибке — только предупреждение. */
    ~CudaStream() { cudaWarn(cudaStreamDestroy(stream_), "cudaStreamDestroy"); }

    /** @return Дескриптор cudaStream_t для передачи в CUDA Runtime API. */
    cudaStream_t get() const noexcept { return stream_; }

private:
    cudaStream_t stream_{}; ///< Дескриптор потока CUDA.
};
