@echo off
rem Membuka aplikasi. Di laptop baru, setup.ps1 memasang dulu semua yang belum ada.
cd /d "%~dp0"
set "SIAP=1"
venv\Scripts\python.exe -c "" >nul 2>&1 || set "SIAP="
fc /b requirements.txt venv\requirements.terpasang.txt >nul 2>&1 || set "SIAP="
fc /b constraints.txt venv\constraints.terpasang.txt >nul 2>&1 || set "SIAP="
if not defined SIAP powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 || (pause & exit /b 1)
start "" venv\Scripts\pythonw.exe gui.py
