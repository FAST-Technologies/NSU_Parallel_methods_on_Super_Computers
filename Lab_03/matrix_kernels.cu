/**
 * @file matrix_kernels.cu
 * @brief Реализация CUDA-ядер и вспомогательных функций
 *        для умножения матриц.
 *
 * @details Полные описания API — в matrix_kernels.hpp; здесь даны
 *          краткие пояснения к реализациям и документация внутренних
 *          вспомогательных функций проверки.
 *
 * @author F.A.S.T. DEVELOPMENT aka Ямщиков Владимир, группа 26162.
 * @date 02.12.2026.
 * @version 3.1.
 */

#include "matrix_kernels.hpp"

__global__ void matrixMultNaive(
    const BASE_TYPE* A,
    const BASE_TYPE* B,
    BASE_TYPE* C,
    int N,
    int rows
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int localRow = blockIdx.y * blockDim.y + threadIdx.y;

    if (localRow >= rows || col >= N) {
        return;
    }

    BASE_TYPE sum = BASE_TYPE{0};

    for (int k = 0; k < N; ++k) {
        sum += A[localRow * N + k] * B[k * N + col];
    }

    C[localRow * N + col] = sum;
}

__global__ void matrixMultTiledDynamic(
    const BASE_TYPE* A,
    const BASE_TYPE* B,
    BASE_TYPE* C,
    int N,
    int rows
) {
    extern __shared__ BASE_TYPE sharedMem[];

    const int tileSize = blockDim.x;

    BASE_TYPE* shared_A = sharedMem;
    BASE_TYPE* shared_B = sharedMem + tileSize * tileSize;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int col = blockIdx.x * tileSize + tx;
    const int localRow = blockIdx.y * tileSize + ty;

    BASE_TYPE sum = BASE_TYPE{0};

    const int numTiles = (N + tileSize - 1) / tileSize;

    for (int tile = 0; tile < numTiles; ++tile) {
        const int aCol = tile * tileSize + tx;
        const int bRow = tile * tileSize + ty;

        // Загрузка тайла A.
        if (localRow < rows && aCol < N) {
            shared_A[ty * tileSize + tx] =
                A[localRow * N + aCol];
        } else {
            shared_A[ty * tileSize + tx] = BASE_TYPE{0};
        }

        // Загрузка тайла B.
        if (bRow < N && col < N) {
            shared_B[ty * tileSize + tx] =
                B[bRow * N + col];
        } else {
            shared_B[ty * tileSize + tx] = BASE_TYPE{0};
        }

        __syncthreads();

        // Вычисление частичной суммы.
        for (int k = 0; k < tileSize; ++k) {
            sum += shared_A[ty * tileSize + k] *
                   shared_B[k * tileSize + tx];
        }

        // Синхронизация перед загрузкой следующего тайла.
        __syncthreads();
    }

    if (localRow < rows && col < N) {
        C[localRow * N + col] = sum;
    }
}

void initMatrix(std::vector<BASE_TYPE>& mat, int N) {
    if (N <= 0) {
        throw std::invalid_argument(
            "Matrix dimension must be positive"
        );
    }

    const std::size_t expectedSize =
        static_cast<std::size_t>(N) * N;

    if (mat.size() != expectedSize) {
        mat.resize(expectedSize);
    }

    for (std::size_t i = 0; i < mat.size(); ++i) {
        const double randomValue =
            static_cast<double>(std::rand()) /
            static_cast<double>(RAND_MAX);

        mat[i] = static_cast<BASE_TYPE>(
            randomValue * 10.0 - 5.0
        );
    }
}

// ============================================================
// Вспомогательные функции проверки результатов
// ============================================================

namespace detail {

double verificationTolerance(double referenceRms, int N) {
    return kToleranceSafetyFactor
         * kMachineEpsilon
         * std::sqrt(static_cast<double>(N))
         * std::max(referenceRms, 1.0);
}

bool verifyRows(
    const std::vector<BASE_TYPE>& result,
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    int N
) {
    std::vector<int> rows = {0, N / 2, N - 1};

    const int chunk = (N + NUM_STREAMS - 1) / NUM_STREAMS;

    for (int c = 0; c < NUM_STREAMS; ++c) {
        const int first = c * chunk;

        if (first >= N) {
            break;
        }

        rows.push_back(first);
        rows.push_back(std::min(N, first + chunk) - 1);
    }

    std::sort(rows.begin(), rows.end());
    rows.erase(
        std::unique(rows.begin(), rows.end()),
        rows.end()
    );

    const std::size_t n = static_cast<std::size_t>(N);

    std::vector<std::vector<double>> reference;
    reference.reserve(rows.size());

    double sumSq = 0.0;

    for (int row : rows) {
        std::vector<double> acc(n, 0.0);

        for (std::size_t k = 0; k < n; ++k) {
            const double a = static_cast<double>(
                A[static_cast<std::size_t>(row) * n + k]
            );

            const BASE_TYPE* bRow = B.data() + k * n;

            for (std::size_t col = 0; col < n; ++col) {
                acc[col] += a * static_cast<double>(bRow[col]);
            }
        }

        for (double v : acc) {
            sumSq += v * v;
        }

        reference.push_back(std::move(acc));
    }

    const double rms = std::sqrt(
        sumSq /
        (static_cast<double>(rows.size()) * static_cast<double>(n))
    );

    const double tolerance = verificationTolerance(rms, N);

    for (std::size_t r = 0; r < rows.size(); ++r) {
        for (std::size_t col = 0; col < n; ++col) {
            const double gpu = static_cast<double>(
                result[static_cast<std::size_t>(rows[r]) * n + col]
            );

            const double diff = std::fabs(
                gpu - reference[r][col]
            );

            if (!(diff <= tolerance)) {
                std::cerr
                    << "Row verification failed at ("
                    << rows[r] << ", " << col
                    << "): result = " << gpu
                    << ", reference = " << reference[r][col]
                    << ", difference = " << diff
                    << ", tolerance = " << tolerance
                    << '\n';

                return false;
            }
        }
    }

    return true;
}

} // namespace detail

bool verifyResult(
    const std::vector<BASE_TYPE>& result,
    const std::vector<BASE_TYPE>& reference,
    int N
) {
    if (N <= 0) {
        std::cerr << "Verification failed: invalid matrix dimension\n";
        return false;
    }

    const std::size_t expectedSize =
        static_cast<std::size_t>(N) * N;

    if (result.size() != expectedSize ||
        reference.size() != expectedSize) {
        std::cerr << "Verification failed: matrix size mismatch\n";
        return false;
    }

    double referenceSumSq = 0.0;

    for (std::size_t i = 0; i < expectedSize; ++i) {
        const double gpuValue =
            static_cast<double>(result[i]);

        const double referenceValue =
            static_cast<double>(reference[i]);

        if (!std::isfinite(gpuValue) ||
            !std::isfinite(referenceValue)) {
            std::cerr
                << "Verification failed: non-finite value at index "
                << i << '\n';

            return false;
        }

        referenceSumSq += referenceValue * referenceValue;
    }

    const double referenceRms =
        std::sqrt(referenceSumSq / static_cast<double>(expectedSize));

    const double tolerance =
        detail::verificationTolerance(referenceRms, N);

    for (std::size_t i = 0; i < expectedSize; ++i) {
        const double gpuValue =
            static_cast<double>(result[i]);

        const double referenceValue =
            static_cast<double>(reference[i]);

        const double difference =
            std::fabs(gpuValue - referenceValue);

        if (difference > tolerance) {
            std::cerr
                << "Verification failed at index " << i
                << ": result = " << gpuValue
                << ", reference = " << referenceValue
                << ", difference = " << difference
                << ", tolerance = " << tolerance
                << '\n';

            return false;
        }
    }

    return true;
}

bool verifySampled(
    const std::vector<BASE_TYPE>& result,
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    int N,
    int samples
) {
    if (N <= 0) {
        std::cerr << "Verification failed: invalid matrix dimension\n";
        return false;
    }

    const std::size_t expectedSize =
        static_cast<std::size_t>(N) * N;

    if (result.size() != expectedSize ||
        A.size() != expectedSize ||
        B.size() != expectedSize) {
        std::cerr << "Verification failed: matrix size mismatch\n";
        return false;
    }

    for (std::size_t i = 0; i < expectedSize; ++i) {
        if (!std::isfinite(static_cast<double>(result[i]))) {
            std::cerr
                << "Verification failed: non-finite result at index "
                << i << '\n';

            return false;
        }
    }

    struct Point {
        int row; ///< Строка проверяемого элемента.
        int col; ///< Столбец проверяемого элемента.
    };

    std::vector<Point> points;
    points.reserve(static_cast<std::size_t>(std::max(samples, 0)) + 4);

    points.push_back({0, 0});
    points.push_back({0, N - 1});
    points.push_back({N - 1, 0});
    points.push_back({N - 1, N - 1});

    // Детерминированная псевдослучайная выборка.
    std::uint64_t state = 123456789ULL;

    const auto nextIndex = [&state, N]() -> int {
        state = state * 6364136223846793005ULL
                      + 1442695040888963407ULL;

        return static_cast<int>(
            state % static_cast<std::uint64_t>(N)
        );
    };

    for (int s = 0; s < std::max(samples, 0); ++s) {
        const int row = nextIndex();
        const int col = nextIndex();

        points.push_back({row, col});
    }

    std::vector<double> referenceValues(points.size());
    double referenceSumSq = 0.0;

    // Независимый CPU-эталон.
    for (std::size_t p = 0; p < points.size(); ++p) {
        const int row = points[p].row;
        const int col = points[p].col;

        double sum = 0.0;

        for (int k = 0; k < N; ++k) {
            const double a =
                static_cast<double>(
                    A[static_cast<std::size_t>(row) * N + k]
                );

            const double b =
                static_cast<double>(
                    B[static_cast<std::size_t>(k) * N + col]
                );

            sum += a * b;
        }

        if (!std::isfinite(sum)) {
            std::cerr
                << "Verification failed: non-finite CPU reference at ("
                << row << ", " << col << ")\n";

            return false;
        }

        referenceValues[p] = sum;
        referenceSumSq += sum * sum;
    }

    const double referenceRms =
        std::sqrt(
            referenceSumSq / static_cast<double>(points.size())
        );

    const double tolerance =
        detail::verificationTolerance(referenceRms, N);

    for (std::size_t p = 0; p < points.size(); ++p) {
        const int row = points[p].row;
        const int col = points[p].col;

        const std::size_t index =
            static_cast<std::size_t>(row) * N + col;

        const double gpuValue =
            static_cast<double>(result[index]);

        const double referenceValue = referenceValues[p];

        const double difference =
            std::fabs(gpuValue - referenceValue);

        if (difference > tolerance) {
            std::cerr
                << "Verification failed at (" << row << ", " << col << ")"
                << ": result = " << gpuValue
                << ", reference = " << referenceValue
                << ", difference = " << difference
                << ", tolerance = " << tolerance
                << '\n';

            return false;
        }
    }

    return detail::verifyRows(result, A, B, N);
}

void computeCPU(
    const std::vector<BASE_TYPE>& A,
    const std::vector<BASE_TYPE>& B,
    std::vector<BASE_TYPE>& C,
    int N
) {
    if (N <= 0) {
        throw std::invalid_argument(
            "Matrix dimension must be positive"
        );
    }

    const std::size_t expectedSize =
        static_cast<std::size_t>(N) * N;

    if (A.size() != expectedSize ||
        B.size() != expectedSize) {
        throw std::invalid_argument(
            "Input matrix size mismatch"
        );
    }

    C.resize(expectedSize);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double sum = 0.0;

            for (int k = 0; k < N; ++k) {
                sum +=
                    static_cast<double>(A[i * N + k]) *
                    static_cast<double>(B[k * N + j]);
            }

            C[i * N + j] = static_cast<BASE_TYPE>(sum);
        }
    }
}