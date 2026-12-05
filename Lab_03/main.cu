/**
 * @brief Точка входа лабораторной работы №3.
 *
 * @details Выполняет серию экспериментов по сравнению алгоритмов
 *          умножения квадратных матриц и стратегий передачи данных
 *          между оперативной памятью CPU и памятью GPU.
 *
 *          Поддерживает полный бенчмарк и одиночный запуск с заданным N.
 *
 *          Для каждого размера матриц:
 *          1. Создаёт и инициализирует входные матрицы A и B.
 *          2. Вычисляет эталонный результат на CPU для небольших матриц.
 *          3. Выполняет прогревочные и измерительные запуски алгоритмов.
 *          4. Проверяет вычисленный результат.
 *          5. Вычисляет медианное и минимальное время выполнения.
 *          6. Сохраняет результаты экспериментов в CSV-файл.
 *
 *          Для N > 1024 полный CPU-эталон не вычисляется: используется
 *          verifySampled (выборочные элементы и полные строки на границах
 *          чанков стримов).
 *
 * @param argc Количество аргументов командной строки.
 * @param argv Аргументы командной строки.
 * @return 0 при успешном завершении; 1 при фатальной ошибке;
 *         2, если часть случаев не выполнена или не прошла проверку.
 */
int main(int argc, char** argv) try {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif

    if (argc == 2 && std::string_view(argv[1]) == "--list-sizes") {
        for (int size : MATRIX_SIZES) {
            std::cout << size << '\n';
        }
        return EXIT_SUCCESS;
    }

    std::vector<int> matrixSizes;
    bool singleRun = false;
    int blockSize = TILE_SIZE;

    if (!parseArguments(argc, argv, matrixSizes, singleRun, blockSize)) {
        return (argc == 2 &&
                (std::string_view(argv[1]) == "--help" ||
                 std::string_view(argv[1]) == "-h"))
            ? EXIT_SUCCESS
            : EXIT_FATAL;
    }
    setBlockSize(blockSize);
    const int cpuMaxN = cpuBaselineMaxN();
    std::srand(42);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << (singleRun ? "\n[SINGLE-RUN MODE]\n"
                            : "\n[FULL BENCHMARK MODE]\n");

    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::cerr << "Fatal: no CUDA devices found\n";
        return EXIT_FATAL;
    }

    printGPUInfo();
    const GPUInfo gpuInfo = getGPUInfo();
    const bool isFloat = std::is_same_v<BASE_TYPE, float>;
    const double gpuPeak = isFloat ? gpuInfo.gpu.peakFP32TFLOPS
                                   : gpuInfo.gpu.peakFP64TFLOPS;

    // if (gpuInfo.cpu.pCore.cpuId < 0 ||
    //     gpuInfo.cpu.pCore.peakFP32GFLOPS <= 0.0 ||
    //     gpuInfo.cpu.pCore.peakFP64GFLOPS <= 0.0) {
    //     std::cerr
    //         << "Fatal: P-core CPU peak is unavailable. "
    //         << "Check CPU topology and LAB_CPU_PCORE_* settings.\n";
    //     return EXIT_FATAL;
    // }
    const bool cpuPcorePeakAvailable =
        gpuInfo.cpu.pCore.cpuId >= 0 &&
        gpuInfo.cpu.pCore.peakFP32GFLOPS > 0.0 &&
        gpuInfo.cpu.pCore.peakFP64GFLOPS > 0.0;

    if (!cpuPcorePeakAvailable) {
        std::cerr
            << "Warning: P-core CPU peak is unavailable. "
            << "CPU theoretical peak metrics will be reported as N/A.\n";
    }

    std::cout << "========== THEORETICAL PEAK (" << kPrecisionName << ") ==========\n"
              << "CUDA devices visible: " << deviceCount << " (used: 1)\n"
              << "GPU: 2 x " << gpuInfo.gpu.clockMHz << " MHz x "
              << gpuInfo.gpu.smCount << " SM x "
              << (isFloat ? gpuInfo.gpu.fp32PerSM : gpuInfo.gpu.fp64PerSM)
              << " cores/SM";
    printMetric(" = ", gpuPeak, " TFLOPS\n");
    if (!(gpuPeak > 0.0)) {
        std::cout << " (unknown architecture: set LAB_GPU_FP32_PER_SM / "
                     "LAB_GPU_FP64_PER_SM)\n";
    }
    const auto printCpuCore = [](const char* name,
                                const CpuCorePeak& core) {
        std::cout << name << ":\n";

        std::cout << "  CPU id: " << core.cpuId << '\n';
        std::cout << "  Physical cores: " << core.coreCount << '\n';
        std::cout << "  Reported clock: " << core.clockGHz
          << " GHz (" << core.clockSource << ")\n";

        std::cout << "  FP32: "
                << core.fp32FlopsPerCycle << " FLOP/cycle";
        printMetric(" -> ", core.peakFP32GFLOPS, " GFLOPS per core\n");

        std::cout << "  FP64: "
                << core.fp64FlopsPerCycle << " FLOP/cycle";
        printMetric(" -> ", core.peakFP64GFLOPS, " GFLOPS per core\n");

        printMetric("  Aggregate FP32: ",
                    core.aggregateFP32GFLOPS, " GFLOPS\n");

        printMetric("  Aggregate FP64: ",
                    core.aggregateFP64GFLOPS, " GFLOPS\n");
    };

    std::cout << "\nCPU theoretical peak:\n";

#ifdef _WIN32

    // Windows: однородная топология CPU.
    if (cpuPcorePeakAvailable) {
        printCpuCore("CPU cores", gpuInfo.cpu.pCore);
    } else {
        std::cout << "CPU cores: N/A (topology not detected)\n";
    }

#elif defined(__linux__)

    // Linux: раздельное отображение P-core и E-core.
    if (cpuPcorePeakAvailable) {
        printCpuCore("P-cores", gpuInfo.cpu.pCore);
    } else {
        std::cout << "P-cores: N/A (topology not detected)\n";
    }

    if (gpuInfo.cpu.eCore.cpuId >= 0) {
        printCpuCore("E-cores", gpuInfo.cpu.eCore);
    } else {
        std::cout << "E-cores: N/A (topology not detected)\n";
    }

#endif

#ifdef _WIN32
    // Однородная топология Windows CPU: E-cores не предусмотрены.
#elif defined(__linux__)
    if (!gpuInfo.cpu.hybridTopologyDetected) {
        std::cout
            << "  Warning: hybrid CPU topology was not detected; "
            << "E-core peak is unavailable.\n";
    }
#endif
    std::cout << "\n\nBlock size: " << getBlockSize() << " x " << getBlockSize() << '\n';

    // Алгоритмы умножения матриц, участвующие в сравнении.
    const std::vector<Algorithm> algorithms = {
        Algorithm::Naive,
        Algorithm::StaticTiled,
        Algorithm::DynamicTiled,
        Algorithm::cuBLAS
    };

    // Базовые стратегии размещения памяти и потоковой передачи данных.
    std::vector<MemoryStrategy> strategies = {
        MemoryStrategy::Pageable,
        MemoryStrategy::Pinned,
        MemoryStrategy::PageableStreams,
        MemoryStrategy::PinnedStreams
    };

    // Unified Memory включается с учётом платформы и возможностей GPU.
#ifdef __linux__
    if (isUnifiedPrefetchSupported()) {
        strategies.push_back(MemoryStrategy::UnifiedPrefetch);
    } else {
        std::cout
            << "Skipping Unified Prefetch: "
            << "GPU does not support concurrent managed access.\n";
    }
    strategies.push_back(MemoryStrategy::UnifiedManaged);
#elif defined(_WIN32)
    strategies.push_back(MemoryStrategy::UnifiedManaged);

    std::cout
        << "Note: Windows Unified Memory has limited support "
        << "(concurrentManagedAccess = 0). "
        << "Performance may be significantly lower.\n";
#endif

    // Раздельные файлы для полного и одиночного режимов.
    const std::string csvFileName =
        std::string(singleRun ? "cuda_lab3_single" : "cuda_lab3") +
        (isFloat ? "_f32" : "_f64") +
        "_b" + std::to_string(getBlockSize()) +
        (singleRun ? "_N" + std::to_string(matrixSizes.front()) : "") +
        ".csv";

    std::ofstream csv(csvFileName, std::ios::out | std::ios::trunc);

    if (!csv.is_open()) {
        std::cerr << "Cannot open CSV file: " << csvFileName << '\n';
        return EXIT_FATAL;
    }

    writeCSVHeader(csv);

    int failedCases = 0;

    for (int N : matrixSizes) {
        std::cout << "\n====================================\n";
        std::cout << "MATRIX SIZE: " << N << " x " << N << '\n';
        std::cout << "====================================\n";

        // Pinned-буферы освобождаются при любом выходе из итерации
        // (до выделения матриц следующего N и до уничтожения CUDA-контекста).
        struct PinnedRelease {
            ~PinnedRelease() { releasePinnedHost(); }
        } pinnedRelease;

        // Ошибка подготовки одного размера не отменяет остальные.
        std::vector<BASE_TYPE> A, B, C, C_reference;
        double cpuBaselineMs = 0.0;

        try {
            const std::size_t matrixElements =
                static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
            A.resize(matrixElements);
            B.resize(matrixElements);
            C.resize(matrixElements);

            initMatrix(A, N);
            initMatrix(B, N);

            // Полный CPU-эталон вычисляется только для небольших матриц.
            if (N <= 1024) {
                std::cout << "Computing CPU reference...\n";
                computeCPU(A, B, C_reference, N);
            } else {
                std::cout
                    << "CPU full reference skipped (N > 1024).\n"
                    << "Independent sampled CPU verification will be used.\n";
            }

            if (N <= cpuMaxN) {
                std::cout << "\nBenchmarking CPU baseline...\n";
                std::vector<BASE_TYPE> C_cpu;
                cpuBaselineMs = benchmarkCPU(A, B, C_cpu, N, gpuInfo.cpu.pCore.cpuId);
                std::cout << "CPU baseline: " << cpuBaselineMs << " ms\n";
            } else {
                std::cout << "CPU baseline skipped (N > " << cpuMaxN
                          << ", see LAB_CPU_MAX_N).\n";
            }
        }
        catch (const std::bad_alloc&) {
            std::cerr << "Error: not enough host memory for N = " << N
                      << ", size skipped\n";
            ++failedCases;
            continue;
        }

        // Pinned host-буферы: разовая подготовка вне замеров (как и
        // заполнение std::vector для Pageable). При неудаче стратегии
        // Pinned / Pinned Streams получат статус ERROR, остальные выполнятся.
        try {
            const double pinnedPrepMs = preparePinnedHost(A, B, N);
            std::cout << "Pinned host buffers (3 x N^2, one-time "
                      << "cudaMallocHost + fill): " << pinnedPrepMs << " ms\n";
        }
        catch (const std::exception& error) {
            std::cerr << "Warning: cannot prepare pinned host buffers for N = "
                      << N << ": " << error.what() << '\n';
            releasePinnedHost();
            cudaGetLastError();
        }

        // Для SpeedupPageable нужны результаты всех стратегий одного N.
        std::vector<BenchmarkResult> allResults;

        for (MemoryStrategy strategy : strategies) {
            std::cout << "\nMemory strategy: "
                      << strategyName(strategy) << '\n';

            std::vector<BenchmarkResult> strategyResults;
            bool contextAlive = true;

            for (Algorithm algorithm : algorithms) {
                if (algorithm == Algorithm::cuBLAS && blockSize != TILE_SIZE) {
                    std::cout
                        << "  Algorithm: cuBLAS ... SKIPPED "
                        << "(block-size independent; measured at TILE_SIZE = "
                        << TILE_SIZE << ")\n";
                    continue;
                }
                std::cout << "  Algorithm: " << algorithmName(algorithm)
                          << " ... " << std::flush;

                BenchmarkResult result;
                result.N = N;
                result.blockSize = algorithm == Algorithm::cuBLAS ? 0 : getBlockSize();
                result.precision = kPrecisionName;
                result.strategy = strategyName(strategy);
                result.algorithm = algorithmName(algorithm);
                result.cpuMs = cpuBaselineMs;

                // Решётка блоков; cuBLAS выбирает конфигурацию сам.
                if (algorithm != Algorithm::cuBLAS) {
                    const bool streaming =
                        strategy == MemoryStrategy::PageableStreams ||
                        strategy == MemoryStrategy::PinnedStreams;
                    const int parts = streaming ? std::min(NUM_STREAMS, N) : 1;
                    const int rows = (N + parts - 1) / parts;
                    result.gridX = (N + blockSize - 1) / blockSize;
                    result.gridY = (rows + blockSize - 1) / blockSize;
                }

                contextAlive = measureCase(
                    algorithm, strategy, A, B, C, C_reference, N, result);

                if (result.status == "OK" || result.status == "VERIFY_FAILED") {
                    std::cout
                        << (result.verified ? "OK" : "FAILED")
                        << " | H2D: " << result.h2dMedian
                        << " ms | Kernel: " << result.kernelMedian
                        << " ms | D2H: " << result.d2hMedian
                        << " ms | Total: " << result.totalMedian
                        << " ms\n";
                } else {
                    std::cout << result.status << '\n';
                    std::cerr << "    " << result.error << '\n';
                }
                if (result.status != "OK") {
                    ++failedCases;
                }

                strategyResults.push_back(result);
                if (!contextAlive) {
                    break;
                }
            }

            allResults.insert(
                allResults.end(), strategyResults.begin(), strategyResults.end());

            if (!contextAlive) {
                // Сохраняем уже завершённые случаи текущего N, даже если
                // CUDA-контекст стал непригоден до окончания всех стратегий.
                calculateBenchmarkMetrics(allResults, gpuInfo);
                for (const BenchmarkResult& partialResult : allResults) {
                    writeCSVRow(csv, partialResult, gpuInfo);
                }
                std::cerr << "Fatal: GPU context is no longer usable. "
                             "Partial results saved to " << csvFileName << '\n';
                return EXIT_FATAL;
            }
        }

        // Теперь доступны и строки Pageable, и строки остальных стратегий.
        calculateBenchmarkMetrics(allResults, gpuInfo);

        for (const BenchmarkResult& result : allResults) {
            writeCSVRow(csv, result, gpuInfo);

            std::cout << "\n  [" << result.strategy << " | "
                      << result.algorithm << "] " << result.status << '\n';
            printMetric("    Kernel: ", result.gflopsKernel, " GFLOPS");
            printMetric(" | of GPU peak: ", result.peakUtilizationKernelPct, "%");
            printMetric("\n    Total: ", result.gflopsTotal, " GFLOPS");
            printMetric(" | of GPU peak: ", result.peakUtilizationTotalPct, "%");
            printMetric("\n    CPU: ", result.cpuGflops, " GFLOPS");
#ifdef _WIN32
            printMetric(" | of 1 CPU core peak: ",
                        result.cpuPcorePeakUtilizationPct, "%");
#else
            printMetric(" | of 1 P-core peak: ",
                        result.cpuPcorePeakUtilizationPct, "%");
#endif
            printMetric("\n    CPU speedup (Kernel): ", result.speedupCPUKernel, "x");
            printMetric(" | (Total): ", result.speedupCPUTotal, "x");
            printMetric("\n    Naive speedup (Kernel): ", result.speedupNaiveKernel, "x");
            printMetric(" | (Total): ", result.speedupNaiveTotal, "x");
            printMetric("\n    Pageable speedup (Kernel): ", result.speedupPageableKernel, "x");
            printMetric(" | (Total): ", result.speedupPageableTotal, "x");
            std::cout << '\n';
        }
    }

    csv.close();
    if (csv.fail()) {
        std::cerr << "Error: cannot finalize " << csvFileName << '\n';
        return EXIT_FATAL;
    }

    std::cout << "\n====================================\n";
    std::cout << "BENCHMARK FINISHED\n";
    std::cout << "Results saved to " << csvFileName << '\n';
    if (failedCases > 0) {
        std::cout << "Failed cases: " << failedCases
                  << " (see Status column)\n";
    }
    std::cout << "====================================\n";

    return failedCases == 0 ? EXIT_SUCCESS : EXIT_PARTIAL;
}
catch (const std::exception& error) {
    std::cerr << "Fatal: " << error.what() << '\n';
    return EXIT_FATAL;
}