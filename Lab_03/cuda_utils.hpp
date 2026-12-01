/**
 * @file cuda_utils.hpp
 * @brief Обработка ошибок CUDA / cuBLAS и RAII-обёртки над ресурсами.
 *
 * @details Ошибки не завершают программу из места возникновения, а передаются
 *          исключением CudaError вызывающей стороне. Ресурсы освобождаются
 *          деструкторами, поэтому ошибка в середине эксперимента не приводит
 *          к утечкам и не мешает следующим экспериментам.
 *
 * @author F.A.S.T. DEVELOPMENT aka Ямщиков Владимир, группа 26162.
 * @date 15.11.2026.
 * @version 3.0.
 */

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>

/** @brief Ошибка вызова CUDA Runtime или cuBLAS. */
class CudaError : public std::runtime_error {
public:
    CudaError(const std::string& what, bool outOfMemory)
        : std::runtime_error(what), outOfMemory_(outOfMemory) {}

    /** @return true, если причина ошибки - нехватка памяти. */
    bool outOfMemory() const noexcept { return outOfMemory_; }

private:
    bool outOfMemory_;
};

/**
 * @brief Макрос для проверки кода возврата функции CUDA Runtime API.
 *
 * @details Выполняет переданный вызов CUDA-функции и проверяет
 *          полученный код ошибки. При возникновении ошибки выводит
 *          её описание, имя исходного файла и номер строки,
 *          после чего завершает выполнение программы.
 *
 * @param call Вызов функции CUDA Runtime API, возвращающей cudaError_t.
 *
 * @note Макрос предназначен для проверки синхронных кодов возврата.
 *       Для обнаружения ошибок асинхронного выполнения необходимо
 *       дополнительно использовать синхронизацию CUDA.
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

/** @brief Проверка в деструкторах: исключения запрещены, только сообщение. */
inline void cudaWarn(cudaError_t err, const char* action) noexcept
{
    if (err != cudaSuccess) {
        std::cerr << "Warning: " << action << " failed: "
                  << cudaGetErrorString(err) << '\n';
    }
}

/** @brief Вид выделяемой памяти. */
enum class MemoryKind { Device, PinnedHost, Managed };

/** @brief Буфер CUDA, освобождаемый автоматически. */
template <typename T, MemoryKind Kind>
class CudaBuffer {
public:
    CudaBuffer() = default;
    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;
    ~CudaBuffer() { release(); }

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

    T* get() const noexcept { return ptr_; }

private:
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

    T* ptr_ = nullptr;
};

/** @brief CUDA-событие, уничтожаемое автоматически. */
class CudaEvent {
public:
    CudaEvent() { CUDA_CHECK(cudaEventCreate(&event_)); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    ~CudaEvent() { cudaWarn(cudaEventDestroy(event_), "cudaEventDestroy"); }
    cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_{};
};

/** @brief Неблокирующий CUDA stream, уничтожаемый автоматически. */
class CudaStream {
public:
    CudaStream()
    {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    ~CudaStream() { cudaWarn(cudaStreamDestroy(stream_), "cudaStreamDestroy"); }
    cudaStream_t get() const noexcept { return stream_; }

private:
    cudaStream_t stream_{};
};
