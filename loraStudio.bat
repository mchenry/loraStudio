@echo off
rem Starts LoRA Studio; the first time, it runs setup. Keep this window open while you use it.
setlocal
cd /d "%~dp0"
if not exist .venv\ready-3 (
    echo First run: setting up LoRA Studio. This downloads several GB.
    call setup.bat
    if errorlevel 1 (
        echo.
        echo Setup failed - see the messages above.
        pause
        exit /b 1
    )
)
rem A shortcut with the LoRA Studio icon.
if not exist "LoRA Studio.lnk" (
    powershell -NoProfile -Command "$s = (New-Object -ComObject WScript.Shell).CreateShortcut('%CD%\LoRA Studio.lnk'); $s.TargetPath = '%CD%\loraStudio.bat'; $s.WorkingDirectory = '%CD%'; $s.IconLocation = '%CD%\assets\icon.ico'; $s.Description = 'LoRA Studio'; $s.Save()" >nul 2>nul
    if exist "LoRA Studio.lnk" echo Created the LoRA Studio shortcut - copy it to your Desktop or Start menu if you like.
)

rem Keys, if you keep them in files here. A variable that is already set wins.
if not defined ELEVENLABS_API_KEY if exist elevenlabs_key.txt set /p ELEVENLABS_API_KEY=<elevenlabs_key.txt
if not defined HF_TOKEN if exist hf_token.txt set /p HF_TOKEN=<hf_token.txt

rem Turns off optional Transformers speed-up code that needs triton, which setup doesn't install.
set "USE_HUB_KERNELS=NO"

.venv\Scripts\python lora\app.py %*
if errorlevel 1 pause
