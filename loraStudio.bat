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
rem Keys, if you keep them in files here. A variable that is already set wins.
if not defined ELEVENLABS_API_KEY if exist elevenlabs_key.txt set /p ELEVENLABS_API_KEY=<elevenlabs_key.txt
if not defined HF_TOKEN if exist hf_token.txt set /p HF_TOKEN=<hf_token.txt

.venv\Scripts\python lora\app.py %*
if errorlevel 1 pause
