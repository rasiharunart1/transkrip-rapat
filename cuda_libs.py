"""Pustaka NVIDIA (cuBLAS, cuDNN) untuk transkripsi di GPU: diunduh saat diminta, bukan dikemas.

Ukurannya lebih dari 1 GB dan hanya berguna di laptop dengan GPU NVIDIA. Sumbernya paket resmi
NVIDIA di PyPI; sha256 dicek oleh llm.download.
"""
import ctypes
import os
import shutil
import zipfile
from ctypes.util import find_library
from dataclasses import dataclass

from llm import Cancelled, DownloadError, download
from paths import MODELS_DIR

CUDA_DIR = MODELS_DIR / "cuda"
_PYPI = "https://files.pythonhosted.org/packages/"


@dataclass(frozen=True)
class Package:
    name: str
    version: str
    url: str
    sha256: str
    size_mb: int
    preload: tuple      # urut: yang dibutuhkan pustaka lain lebih dulu

    @property
    def folder(self):
        return CUDA_DIR / f"{self.name}-{self.version}"


PACKAGES = (
    Package("cublas", "12.6.4.1",
            _PYPI + "84/f7/985e9bdbe3e0ac9298fcc8cfa51a392862a46a0ffaccbbd56939b62a9c83/"
                    "nvidia_cublas_cu12-12.6.4.1-py3-none-win_amd64.whl",
            "9e4fa264f4d8a4eb0cdbd34beadc029f453b3bafae02401e999cf3d5a5af75f8", 414,
            ("cublasLt64_12.dll", "cublas64_12.dll")),
    # harus sama dengan versi cudnn64_9.dll yang dibawa ctranslate2 (lihat test_cuda_libs)
    Package("cudnn", "9.10.2.21",
            _PYPI + "3d/90/0bd6e586701b3a890fd38aa71c387dab4883d619d6e5ad912ccbd05bfd67/"
                    "nvidia_cudnn_cu12-9.10.2.21-py3-none-win_amd64.whl",
            "c6288de7d63e6cf62988f0923f96dc339cea362decb1bf5b3141883392a7d65e", 660,
            ("cudnn_graph64_9.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll")),
)
DOWNLOAD_MB = sum(p.size_mb for p in PACKAGES)
FREE_MB_NEEDED = 4000      # unduhan + hasil ekstrak, dengan sisa longgar


def is_installed():
    return all((p.folder / dll).exists() for p in PACKAGES for dll in p.preload)


def is_ready():
    """Terpasang oleh aplikasi ini, atau tersedia di PATH lewat CUDA Toolkit."""
    return is_installed() or all(find_library(dll) for p in PACKAGES for dll in p.preload)


def _extract(wheel, target, cancel):
    """Ambil DLL dan lisensi saja. Folder tujuan baru muncul setelah semuanya lengkap."""
    tmp = target.with_name(target.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        with zipfile.ZipFile(wheel) as z:
            for n in z.namelist():
                base = n.rsplit("/", 1)[-1]
                if not (base.lower().endswith(".dll") or base.lower().startswith("license")):
                    continue
                if cancel.is_set():
                    raise Cancelled()
                with z.open(n) as src, open(tmp / base, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
        shutil.rmtree(target, ignore_errors=True)
        tmp.replace(target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def install(on_progress, cancel):
    """Unduh yang belum ada. on_progress(nama, byte_selesai, byte_total)."""
    CUDA_DIR.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(CUDA_DIR).free < FREE_MB_NEEDED << 20:
        raise DownloadError(f"Ruang disk kurang. Sediakan sekitar {FREE_MB_NEEDED // 1000} GB "
                            "lalu coba lagi.")
    for i, p in enumerate(PACKAGES, 1):
        if all((p.folder / dll).exists() for dll in p.preload):
            continue
        name = f"pustaka GPU {i}/{len(PACKAGES)}"
        wheel = CUDA_DIR / p.url.rsplit("/", 1)[-1]
        download(p.url, wheel, p.sha256, lambda d, t: on_progress(name, d, t), cancel)
        try:
            _extract(wheel, p.folder, cancel)
        except (OSError, zipfile.BadZipFile) as e:
            raise DownloadError(f"Pustaka GPU gagal diekstrak: {e}") from e
        finally:
            wheel.unlink(missing_ok=True)


def activate():
    """Muat DLL lebih dulu supaya CTranslate2 menemukannya. Melempar OSError bila gagal.

    Pemeriksaan ini penting: bila cuDNN tidak ditemukan saat dipakai, cuDNN menghentikan
    seluruh aplikasi, bukan melempar galat yang bisa ditangani.
    """
    if is_installed():
        folders = [str(p.folder) for p in PACKAGES]
        path = os.environ.get("PATH", "")
        new = [f for f in folders if f not in path.split(os.pathsep)]
        if new:
            os.environ["PATH"] = os.pathsep.join(new + [path])
        for f in folders:
            os.add_dll_directory(f)
    import ctranslate2  # noqa: F401  memuat cudnn64_9.dll yang jadi induk pustaka cuDNN lain
    for p in PACKAGES:
        for dll in p.preload:
            ctypes.WinDLL(str(p.folder / dll) if is_installed() else dll, winmode=0)
