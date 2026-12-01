Set-Location C:\Master-Thesis-Prototype\master_prototype

$HmaPython = ".\.venv_hma_legacy\Scripts\python.exe"

Write-Host "Waiting for RelSynth and GRDM"

while ($true) {

    $rel = Get-CimInstance Win32_Process |
        Where-Object {
            $_.Name -eq "relsynth.exe" -or
            ($_.Name -eq "python.exe" -and
             $_.CommandLine -match "synthesize_relsynth")
        }

    wsl.exe -- bash -lc "pgrep -f '[o]vernight_grdm.sh' >/dev/null"
    $grdmRunning = ($LASTEXITCODE -eq 0)

    if (-not $rel -and -not $grdmRunning) {
        break
    }

    Write-Host "Waiting - $(Get-Date)"
    Start-Sleep -Seconds 120
}

foreach ($orders in @(50000, 99441)) {

    $output = "results\hma_int\orders_${orders}_seed_42"

    New-Item -ItemType Directory -Force -Path $output | Out-Null

    & $HmaPython src\create_hma_metadata_int.py `
        --orders $orders `
        --seed 42

    if ($LASTEXITCODE -ne 0) {
        throw "HMA metadata creation failed: $orders"
    }

    Write-Host "Starting HMA $orders - $(Get-Date)"

    & $HmaPython -u src\synthesize_hma_sensitivity_v3.py `
        --orders $orders `
        --seed 42 `
        --generation-seed 42 `
        --scale 1.0 `
        --variant categorical `
        2>&1 | Tee-Object -FilePath "$output\overnight.log"

    if ($LASTEXITCODE -ne 0) {
        throw "HMA failed: $orders"
    }

    Write-Host "COMPLETED: HMA $orders - $(Get-Date)"
}

Write-Host "HMA QUEUE FINISHED: $(Get-Date)"
