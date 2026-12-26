@echo off
rem LoRA Studio setup for Windows: creates .venv, installs PyTorch for CUDA and the other packages.
setlocal
cd /d "%~dp0"
set "CHECK=import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)"

set "PY="
for %%V in (3.12 3.11 3.13) do (
    if not defined PY (
        py -%%V -c "%CHECK%" >nul 2>nul && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "%CHECK%" >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo LoRA Studio needs Python 3.11, 3.12 or 3.13, and none was found.
    echo Install Python 3.12 from https://www.python.org/downloads/windows/
    echo and tick "Add python.exe to PATH", then run this again.
    exit /b 1
)
echo Using %PY%:
%PY% --version

if not exist .venv\Scripts\python.exe (
    echo Creating virtual environment...
    %PY% -m venv .venv || exit /b 1
)
.venv\Scripts\python -m pip install --upgrade pip || exit /b 1
.venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126 || exit /b 1
.venv\Scripts\python -m pip install -r requirements.txt || exit /b 1
.venv\Scripts\python -c "import torch, bitsandbytes; assert torch.cuda.is_available(), 'PyTorch cannot see the NVIDIA GPU: update its driver'; print('GPU:', torch.cuda.get_device_name(0))" || exit /b 1
echo ok> .venv\ready-3

echo.
echo Setup complete. Run loraStudio.bat to start.
