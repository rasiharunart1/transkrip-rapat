# Menyiapkan laptop baru: Python, Visual C++ Runtime, pustaka Python, dan model suara.
# Dipanggil otomatis oleh "Transkrip Rapat.bat". Aman dijalankan ulang: yang sudah ada dilewati.
#   powershell -ExecutionPolicy Bypass -File setup.ps1              (model base)
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -Model small
param([ValidateSet("tiny", "base", "small", "medium", "large-v3")][string]$Model = "base")
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$PyVersion = "3.13"     # versi yang diuji bersama constraints.txt
$VenvPy = "venv\Scripts\python.exe"

function Find-Python {
    foreach ($root in "HKCU:", "HKLM:") {
        $key = "$root\Software\Python\PythonCore\$PyVersion\InstallPath"
        if (Test-Path $key) {
            $dir = (Get-Item $key).GetValue("")
            if (-not $dir) { continue }
            $exe = Join-Path $dir "python.exe"
            # Python dari Microsoft Store terdaftar di sini tetapi menolak dijalankan langsung
            $ok = try { & $exe -c "import venv; print('ok')" } catch { "" }
            if ($ok -eq "ok") { return $exe }
        }
    }
}

function Install-WithWinget($Id, $Name, $Url, [string[]]$Extra) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "$Name belum ada dan winget tidak tersedia. Pasang manual dari $Url lalu jalankan lagi."
    }
    Write-Host "Memasang $Name ..."
    & winget install --id $Id --exact --source winget --silent --accept-package-agreements --accept-source-agreements @Extra | Out-Host
}

function Test-Venv {
    if (-not (Test-Path $VenvPy)) { return $false }
    # venv yang disalin dari laptop lain menunjuk ke Python yang tidak ada di sini
    $ver = try { & $VenvPy -c "import sys; print('%d.%d' % sys.version_info[:2])" } catch { "" }
    return ($LASTEXITCODE -eq 0 -and $ver -eq $PyVersion)
}

try {
    if (-not [Environment]::Is64BitOperatingSystem) { throw "Aplikasi ini butuh Windows 64-bit." }

    Write-Host "[1/4] Python dan Visual C++ Runtime"
    if (-not (Test-Path "$env:SystemRoot\System32\msvcp140.dll")) {
        Install-WithWinget "Microsoft.VCRedist.2015+.x64" "Visual C++ Runtime" "https://aka.ms/vs/17/release/vc_redist.x64.exe"
        if (-not (Test-Path "$env:SystemRoot\System32\msvcp140.dll")) { throw "Visual C++ Runtime gagal dipasang." }
    }
    if (-not (Test-Venv)) {
        $python = Find-Python
        if (-not $python) {
            Install-WithWinget "Python.Python.$PyVersion" "Python $PyVersion" "https://www.python.org/downloads/windows/" @("--scope", "user")
            $python = Find-Python
            if (-not $python) { throw "Python $PyVersion gagal dipasang." }
        }
        Write-Host "Membuat lingkungan Python di folder venv ..."
        & $python -m venv --clear venv
        if ($LASTEXITCODE -ne 0) { throw "Folder venv gagal dibuat." }
    }

    Write-Host "[2/4] Pustaka Python (pertama kali bisa beberapa menit)"
    & $VenvPy -m pip install --disable-pip-version-check --quiet --progress-bar on -r requirements.txt -c constraints.txt
    if ($LASTEXITCODE -ne 0) { throw "Pustaka gagal dipasang. Periksa koneksi internet, lalu jalankan lagi." }

    Write-Host "[3/4] Memeriksa pustaka"
    & $VenvPy -c "import PySide6.QtWidgets, numpy, scipy.signal, pyaudiowpatch, faster_whisper, sherpa_onnx, onnxruntime, docx"
    if ($LASTEXITCODE -ne 0) { throw "Ada pustaka yang tidak bisa dimuat. Lihat pesan di atas." }

    Write-Host "[4/4] Model suara"
    & $VenvPy setup_models.py $Model
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Sebagian model belum terunduh. Aplikasi akan mencobanya lagi saat mulai merekam."
    }

    # penanda untuk "Transkrip Rapat.bat": setup diulang hanya bila daftar pustaka berubah
    Copy-Item requirements.txt venv\requirements.terpasang.txt
    Copy-Item constraints.txt venv\constraints.terpasang.txt
    Write-Host "Siap."
}
catch {
    Write-Host ""
    Write-Host "Penyiapan gagal: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
