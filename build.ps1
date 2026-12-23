# Membuat paket "Transkrip Rapat" siap kirim: dist\Transkrip Rapat.zip
#   powershell -ExecutionPolicy Bypass -File build.ps1            (semua model: tiny, base, small)
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Models small,base
param([string[]]$Models = @("tiny", "base", "small"))
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

& .\venv\Scripts\pyinstaller.exe --noconfirm --log-level WARN "Transkrip Rapat.spec"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller gagal" }

$app = "dist\Transkrip Rapat"
$dst = "$app\models"
New-Item -ItemType Directory -Force $dst | Out-Null
Copy-Item models\silero_vad.onnx, models\campplus_en_voxceleb_16k.onnx $dst
New-Item -ItemType Directory -Force "$dst\pyannote-segmentation-3.0" | Out-Null
Copy-Item models\pyannote-segmentation-3.0\model.int8.onnx, models\pyannote-segmentation-3.0\LICENSE "$dst\pyannote-segmentation-3.0"
foreach ($m in $Models) {
    if (-not (Test-Path "models\faster-whisper-$m\model.bin")) { throw "Model $m tidak ada di folder models" }
    Copy-Item -Recurse -Force "models\faster-whisper-$m" $dst
}
Copy-Item -Force "CARA PAKAI.txt" $app

# uji paket hasil build sebelum dikirim
$p = Start-Process -FilePath "$app\Transkrip Rapat.exe" -ArgumentList "--selftest", $Models[-1] -Wait -PassThru
Get-Content "$app\selftest.log"
Remove-Item "$app\selftest.log"
if ($p.ExitCode -ne 0) { throw "Selftest .exe gagal" }

$zip = "dist\Transkrip Rapat.zip"
if (Test-Path $zip) { Remove-Item $zip }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[IO.Compression.ZipFile]::CreateFromDirectory((Resolve-Path $app), "$PSScriptRoot\$zip",
    [IO.Compression.CompressionLevel]::Optimal, $true)
"Selesai: $zip ({0:N0} MB)" -f ((Get-Item $zip).Length / 1MB)
