# Builds float and double versions and runs every combination
# (precision x matrix size x block size).
# Each combination gets its own CSV and log.
#
# Usage:
#   .\benchmark.ps1
#
# Overrides:
#   .\benchmark.ps1 -Sizes 256,512 -BlockSizes 16,32
#   .\benchmark.ps1 -SkipBuild
#   .\benchmark.ps1 -CMakeArgs "-DLAB_CUDA_ARCHS=120"
#
# Results:
#   results\batch_<timestamp>_<hash>\
#       manifest.txt
#       summary.csv
#       failed.txt (only if failures occurred)
#       float\
#       double\

param(
    [int[]]$Sizes,
    [int[]]$BlockSizes = @(2, 4, 8, 16, 32),
    [string[]]$CMakeArgs = @(),
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

# ---------------------------------------------------------------------------
# Paths and configurations.
# ---------------------------------------------------------------------------

$ScriptDir = $PSScriptRoot
$ResultsDir = Join-Path $ScriptDir "results"

$Builds = @(
    @{ Name = "float";  Directory = "build-float";  Tag = "f32"; Double = "OFF" },
    @{ Name = "double"; Directory = "build-double"; Tag = "f64"; Double = "ON" }
)

# Validate parameters.
if ($BlockSizes.Count -eq 0 -or ($BlockSizes | Where-Object { $_ -le 0 })) {
    throw "BlockSizes must contain positive integers."
}

if ($Sizes -and ($Sizes | Where-Object { $_ -le 0 })) {
    throw "Sizes must contain positive integers."
}

# ---------------------------------------------------------------------------
# Create a unique directory for this experiment batch.
# ---------------------------------------------------------------------------

$RunTimestamp = [DateTime]::UtcNow.ToString(
    "yyyyMMddTHHmmss.fffffffZ",
    [Globalization.CultureInfo]::InvariantCulture
)

$Identity = "$RunTimestamp|$ScriptDir|$env:COMPUTERNAME|$PID"

$Sha256 = [System.Security.Cryptography.SHA256]::Create()

try {
    $HashBytes = $Sha256.ComputeHash(
        [System.Text.Encoding]::UTF8.GetBytes($Identity)
    )
}
finally {
    $Sha256.Dispose()
}

$RunHash = [BitConverter]::ToString($HashBytes).
    Replace("-", "").
    Substring(0, 10).
    ToLowerInvariant()

$BatchId = "${RunTimestamp}_${RunHash}"
$BatchDir = Join-Path $ResultsDir "batch_$BatchId"

$Summary = Join-Path $BatchDir "summary.csv"
$FailedList = Join-Path $BatchDir "failed.txt"

New-Item -ItemType Directory -Force -Path $BatchDir | Out-Null

Write-Host "============================================================"
Write-Host "CUDA Lab 03 benchmark"
Write-Host "============================================================"
Write-Host "Batch ID:        $BatchId"
Write-Host "Batch directory: $BatchDir"
Write-Host "Block sizes:     $($BlockSizes -join ' ')"

if ($Sizes) {
    Write-Host "Matrix sizes:    $($Sizes -join ' ')"
}
else {
    Write-Host "Matrix sizes:    from executable configuration"
}

Write-Host "============================================================"

# ---------------------------------------------------------------------------
# Save experiment metadata.
# ---------------------------------------------------------------------------

$ManifestLines = @(
    "Batch ID: $BatchId"
    "UTC start: $RunTimestamp"
    "Hostname: $env:COMPUTERNAME"
    "Script directory: $ScriptDir"
    "Operating system: $([Environment]::OSVersion.VersionString)"
    "PowerShell version: $($PSVersionTable.PSVersion)"
    ""
    "Precision builds:"
    "  float: build-float, MATRIX_USE_DOUBLE=OFF"
    "  double: build-double, MATRIX_USE_DOUBLE=ON"
    ""
    "Matrix sizes: $(if ($Sizes) { $Sizes -join ' ' } else { 'from executable --list-sizes' })"
    "Block sizes: $($BlockSizes -join ' ')"
    "SKIP_BUILD: $([bool]$SkipBuild)"
    "CMAKE_ARGS: $(if ($CMakeArgs) { $CMakeArgs -join ' ' } else { 'default' })"
    ""
    "NUM_WARMUP and NUM_REPEATS:"
    "  See config.hpp in the source tree."
    ""
    "Git commit:"
)

# Git commit.
$GitCommit = "unavailable"

try {
    $GitOutput = & git -C $ScriptDir rev-parse HEAD 2>&1
    if ($LASTEXITCODE -eq 0) {
        $GitCommit = ($GitOutput -join "").Trim()
    }
}
catch {
    $GitCommit = "unavailable"
}

$ManifestLines += $GitCommit
$ManifestLines += ""
$ManifestLines += "Git status:"

try {
    $GitStatus = & git -C $ScriptDir status --short 2>&1
    if ($LASTEXITCODE -eq 0) {
        if ($GitStatus) {
            $ManifestLines += $GitStatus
        }
        else {
            $ManifestLines += "(clean)"
        }
    }
    else {
        $ManifestLines += "unavailable"
    }
}
catch {
    $ManifestLines += "unavailable"
}

$ManifestLines += ""
$ManifestLines += "Source file checksums:"

$SourceFiles = @(
    "benchmark.ps1"
    "benchmark.sh"
    "CMakeLists.txt"
    "config.hpp"
    "main.cu"
    "benchmark.cu"
    "peak.cu"
    "peak.hpp"
)

foreach ($File in $SourceFiles) {
    $Path = Join-Path $ScriptDir $File

    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        $Hash = Get-FileHash -LiteralPath $Path -Algorithm SHA256
        $ManifestLines += "$($Hash.Hash.ToLowerInvariant())  $File"
    }
}

$Manifest = Join-Path $BatchDir "manifest.txt"
$ManifestLines | Set-Content -LiteralPath $Manifest -Encoding UTF8

$Failures = 0

# UTF-8 without BOM for CSV output.
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

# ---------------------------------------------------------------------------
# Run both precision configurations.
# ---------------------------------------------------------------------------

foreach ($Build in $Builds) {

    $BuildDir = Join-Path $ScriptDir $Build.Directory

    Write-Host ""
    Write-Host "============================================================"
    Write-Host "Precision: $($Build.Name)"
    Write-Host "Build directory: $BuildDir"
    Write-Host "============================================================"

    # -----------------------------------------------------------------------
    # Build.
    # -----------------------------------------------------------------------

    if (-not $SkipBuild) {

        Write-Host "Configuring CMake..."

        & cmake `
            -S $ScriptDir `
            -B $BuildDir `
            -DCMAKE_BUILD_TYPE=Release `
            "-DMATRIX_USE_DOUBLE=$($Build.Double)" `
            @CMakeArgs

        if ($LASTEXITCODE -ne 0) {
            throw "CMake configure failed ($($Build.Name))."
        }

        Write-Host "Building Lab_03..."

        & cmake `
            --build $BuildDir `
            --config Release `
            --target Lab_03 `
            --parallel

        if ($LASTEXITCODE -ne 0) {
            throw "Build failed ($($Build.Name))."
        }
    }
    else {
        Write-Host "Build skipped (SkipBuild)."
    }

    # -----------------------------------------------------------------------
    # Find executable.
    #
    # Visual Studio: build-dir\Release\Lab_03.exe
    # Ninja:         build-dir\Lab_03.exe
    # -----------------------------------------------------------------------

    $ExeName = "Lab_03.exe"

    $Candidates = @(
        (Join-Path (Join-Path $BuildDir "Release") $ExeName)
        (Join-Path $BuildDir $ExeName)
    )

    $Executable = $null

    foreach ($Candidate in $Candidates) {
        if (Test-Path -LiteralPath $Candidate -PathType Leaf) {
            $Executable = $Candidate
            break
        }
    }

    if (-not $Executable) {
        throw "Executable not found in $BuildDir. Build the configuration first."
    }

    Write-Host "Executable: $Executable"

    # -----------------------------------------------------------------------
    # Determine matrix sizes.
    # -----------------------------------------------------------------------

    if ($Sizes -and $Sizes.Count -gt 0) {
        $Matrix = @($Sizes)
    }
    else {
        Write-Host "Reading matrix sizes from executable..."

        $ListOutput = & $Executable --list-sizes 2>&1
        $ListExitCode = $LASTEXITCODE

        if ($ListExitCode -ne 0) {
            throw "Cannot get matrix sizes ($($Build.Name))."
        }

        $Matrix = @()

        foreach ($Line in $ListOutput) {
            $Value = "$Line".Trim()

            if (-not $Value) {
                continue
            }

            $ParsedSize = 0

            if (-not [int]::TryParse($Value, [ref]$ParsedSize)) {
                throw "Unexpected output from --list-sizes: $Value"
            }

            $Matrix += $ParsedSize
        }

        if ($Matrix.Count -eq 0) {
            throw "Executable returned an empty matrix-size list."
        }
    }

    Write-Host "Matrix sizes: $($Matrix -join ' ')"
    Write-Host "Block sizes:  $($BlockSizes -join ' ')"

    # Record actual sizes used for this precision.
    $ActualSizesLine = "$($Build.Name) actual matrix sizes: $($Matrix -join ' ')"

    [System.IO.File]::AppendAllText(
        $Manifest,
        "$ActualSizesLine`r`n",
        $Utf8NoBom
    )

    $OutDir = Join-Path $BatchDir $Build.Name
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

    # -----------------------------------------------------------------------
    # Matrix-size and block-size sweep.
    # -----------------------------------------------------------------------

    foreach ($N in $Matrix) {
        foreach ($Block in $BlockSizes) {

            $Source = Join-Path $BuildDir `
                "cuda_lab3_single_$($Build.Tag)_b$($Block)_N$($N).csv"

            $Name = "cuda_lab3_$($Build.Tag)_N$($N)_b$($Block)"

            $Dest = Join-Path $OutDir "$Name.csv"
            $Log = Join-Path $OutDir "$Name.log"

            Write-Host ""
            Write-Host "------------------------------------------------------------"
            Write-Host "Precision: $($Build.Name) | N=$N | Block=${Block}x${Block}"
            Write-Host "------------------------------------------------------------"

            # Remove only stale files in the build directory.
            Remove-Item -Force -ErrorAction SilentlyContinue $Source

            $Code = 0

            Push-Location $BuildDir

            try {
                # Native stderr output must not abort the whole series.
                $ErrorActionPreference = "Continue"

                & $Executable "$N" "$Block" 2>&1 |
                    Tee-Object -FilePath $Log

                $Code = $LASTEXITCODE
            }
            catch {
                $Code = 1
                Write-Host "Execution error: $_" -ForegroundColor Red
                Add-Content -LiteralPath $Log -Value "$_"
            }
            finally {
                $ErrorActionPreference = "Stop"
                Pop-Location
            }

            # ----------------------------------------------------------------
            # Preserve CSV output even if the executable returned an error.
            # ----------------------------------------------------------------

            if (
                (Test-Path -LiteralPath $Source -PathType Leaf) -and
                (Get-Item -LiteralPath $Source).Length -gt 0
            ) {
                Move-Item -Force -LiteralPath $Source -Destination $Dest

                $Lines = [System.IO.File]::ReadAllLines($Dest)

                if ($Lines.Count -eq 0) {
                    Write-Host "ERROR: CSV is empty: $Dest" -ForegroundColor Red
                    $Code = 1
                }
                else {
                    # Create combined summary with exactly one header.
                    if (-not (Test-Path -LiteralPath $Summary)) {
                        [System.IO.File]::WriteAllText(
                            $Summary,
                            "$($Lines[0])`r`n",
                            $Utf8NoBom
                        )
                    }

                    if ($Lines.Count -gt 1) {
                        $DataLines = $Lines | Select-Object -Skip 1

                        [System.IO.File]::AppendAllText(
                            $Summary,
                            (($DataLines -join "`r`n") + "`r`n"),
                            $Utf8NoBom
                        )
                    }

                    Write-Host "Saved: $Dest" -ForegroundColor Green
                }
            }
            elseif ($Code -eq 0) {
                Write-Host "ERROR: executable completed without producing CSV:" `
                    -ForegroundColor Red
                Write-Host "  $Source"

                $Code = 1
            }

            # ----------------------------------------------------------------
            # Record failure but continue remaining combinations.
            # ----------------------------------------------------------------

            if ($Code -ne 0) {

                $Message = "$($Build.Name) N=$N block=$Block exit_code=$Code"

                [System.IO.File]::AppendAllText(
                    $FailedList,
                    "$Message`r`n",
                    $Utf8NoBom
                )

                Write-Host "FAILED: $Message" -ForegroundColor Red

                $Failures++
            }
            else {
                Write-Host "Completed: $($Build.Name) N=$N block=$Block"
            }
        }
    }
}

# ---------------------------------------------------------------------------
# Final report.
# ---------------------------------------------------------------------------

Write-Host ""
Write-Host "============================================================"
Write-Host "Benchmark batch finished"
Write-Host "============================================================"
Write-Host "Batch ID:        $BatchId"
Write-Host "Batch directory: $BatchDir"
Write-Host "Summary CSV:     $Summary"
Write-Host "Failures:        $Failures"

if (Test-Path -LiteralPath $FailedList) {
    Write-Host ""
    Write-Host "Failed experiments:"
    Get-Content -LiteralPath $FailedList
}

Write-Host "============================================================"

if ($Failures -ne 0) {
    exit 1
}

exit 0