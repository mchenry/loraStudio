@echo off
rem Stops this folder's LoRA Studio and anything it left running, without a reboot:
rem   1. Any Python started from this folder's .venv to run a script in lora\ (the page,
rem      or a worker that is training or chatting), plus everything it started.
rem   2. Then reports anything still listening on LoRA Studio's port, 7871. That is only
rem      reported, never ended: it may be another app.
rem Training that is stopped this way keeps only what it had already saved.
setlocal
cd /d "%~dp0"
echo Stopping LoRA Studio...
echo.

set "LS_VENV=%~dp0.venv\Scripts\"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$n = 0; Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.ExecutablePath -and $_.ExecutablePath.StartsWith($env:LS_VENV, 'OrdinalIgnoreCase') -and $_.CommandLine -match 'lora[\\/]\w+\.py' } | ForEach-Object { $n++; Write-Host ('  ending ' + $_.Name + ' (process ' + $_.ProcessId + ')'); taskkill /f /t /pid $_.ProcessId 2>&1 | Out-Null }; if ($n -eq 0) { Write-Host '  nothing of LoRA Studio''s was running' }"

rem Give Windows a moment to release the port, then check it.
timeout /t 2 /nobreak >nul
set "BUSY="
for /f "tokens=5" %%A in ('netstat -ano -p TCP ^| findstr /r /c:":7871  *[^ ]*  *LISTENING"') do (
  set "BUSY=1"
  for /f "tokens=1 delims=," %%N in ('tasklist /fi "PID eq %%A" /fo csv /nh') do (
    echo   port 7871 is still in use by %%~N ^(process %%A^): left alone, end it yourself if it's LoRA Studio's
  )
)

echo.
if defined BUSY (
  echo Done, but something is still using LoRA Studio's port: see above.
  echo To end it:  taskkill /f /t /pid NUMBER
) else (
  echo Done. You can start LoRA Studio, git pull, or move the folder.
  echo If its old window is still open, close it.
)
echo.
pause
