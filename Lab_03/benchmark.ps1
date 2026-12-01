# Builds float and double versions and runs every combination
# (precision x matrix size x block size). Each combination gets its own CSV.
#
# Usage:      .\benchmark.ps1
# Overrides:  .\benchmark.ps1 -Sizes 256,512 -BlockSizes 16,32
#             .\benchmark.ps1 -SkipBuild
#             .\benchmark.ps1 -CMakeArgs "-DLAB_CUDA_ARCHS=120"
param(
    [int[]]$Sizes,
    [int[]]$BlockSizes = @(2, 4, 8, 16, 32),
    [string[]]$CMakeArgs = @(),
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

$ResultsDir = Join-Path $PSScriptRoot "results"
$Summary = Join-Path $ResultsDir "summary.csv"
$FailedList = Join-Path $ResultsDir "failed.txt"

$Builds = @(
    @{ Name = "float";  Directory = "build-float";  Tag = "f32"; Double = "OFF" },
    @{ Name = "double"; Directory = "build-double"; Tag = "f64"; Double = "ON" }
)

New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null
Remove-Item -Force -ErrorAction SilentlyContinue $Summary, $FailedList
$Failures = 0

foreach ($Build in $Builds) {
    $BuildDir = Join-Path $PSScriptRoot $Build.Directory

    if (-not $SkipBuild) {
        Write-Host "=== Building $($Build.Name) ==="
        & cmake -S $PSScriptRoot -B $BuildDir -DCMAKE_BUILD_TYPE=Release "-DMATRIX_USE_DOUBLE=$($Build.Double)" @CMakeArgs
        if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($($Build.Name))." }
        & cmake --build $BuildDir --config Release --target Lab_03 --parallel
        if ($LASTEXITCODE -ne 0) { throw "Build failed ($($Build.Name))." }
    }

    # Visual Studio puts the binary into Release\, Ninja into the build root.
    $ExeName = "Lab_03"
    if ($env:OS -eq "Windows_NT") { $ExeName = "Lab_03.exe" }
    $Executable = @(
        (Join-Path (Join-Path $BuildDir "Release") $ExeName),
        (Join-Path $BuildDir $ExeName)
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1

    if (-not $Executable) {
        throw "Executable not found in $BuildDir. Build the configuration first."
    }

    # Matrix sizes come from config.hpp unless -Sizes is given.
    $Matrix = $Sizes
    if (-not $Matrix) {
        $Matrix = @(& $Executable --list-sizes | ForEach-Object { [int]$_ })
        if ($LASTEXITCODE -ne 0 -or -not $Matrix) { throw "Cannot get matrix sizes." }
    }

    $OutDir = Join-Path $ResultsDir $Build.Name
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

    foreach ($N in $Matrix) {
        foreach ($Block in $BlockSizes) {
            $Source = Join-Path $BuildDir "cuda_lab3_single_$($Build.Tag)_b$($Block)_N$($N).csv"
            $Name = "cuda_lab3_$($Build.Tag)_N$($N)_b$($Block)"
            $Dest = Join-Path $OutDir "$Name.csv"
            $Log = Join-Path $OutDir "$Name.log"

            Write-Host ""
            Write-Host "=== $($Build.Name) | N=$N | block ${Block}x${Block} ==="
            Remove-Item -Force -ErrorAction SilentlyContinue $Source, $Dest

            Push-Location $BuildDir
            try {
                # Messages on stderr must not abort the whole series.
                $ErrorActionPreference = "Continue"
                & $Executable $N $Block 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $Log
                $Code = $LASTEXITCODE
            }
            finally {
                $ErrorActionPreference = "Stop"
                Pop-Location
            }

            # Keep partial results even if the program failed.
            if ((Test-Path $Source) -and (Get-Item $Source).Length -gt 0) {
                Move-Item -Force $Source $Dest
                $Lines = @(Get-Content -Path $Dest -Encoding UTF8)
                if (-not (Test-Path $Summary)) {
                    $Lines[0] | Set-Content -Path $Summary -Encoding UTF8
                }
                $Lines | Select-Object -Skip 1 | Add-Content -Path $Summary -Encoding UTF8
                Write-Host "Saved: $Dest" -ForegroundColor Green
            }
            elseif ($Code -eq 0) {
                $Code = 1
            }

            if ($Code -ne 0) {
                $Message = "$($Build.Name) N=$N block=$Block exit_code=$Code"
                Add-Content -Path $FailedList -Value $Message
                Write-Host $Message -ForegroundColor Red
                $Failures++
            }
        }
    }
}

Write-Host ""
Write-Host "Results directory: $ResultsDir"
Write-Host "Combined table:    $Summary"
if ($Failures -ne 0) {
    Write-Host "Combinations with errors: $Failures (see $FailedList)" -ForegroundColor Red
    exit 2
}
Write-Host "All benchmarks completed successfully."