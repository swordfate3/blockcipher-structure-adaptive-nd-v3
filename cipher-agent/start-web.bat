@echo off
setlocal
chcp 65001 >nul 2>&1

set "SCRIPT_DIR=%~dp0"
set "PS1_FILE=%SCRIPT_DIR%start-web.ps1"

if not exist "%PS1_FILE%" (
    echo [ERROR] Missing launcher script: "%PS1_FILE%"
    pause
    exit /b 1
)

where powershell.exe >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Windows PowerShell (powershell.exe) was not found in PATH.
    pause
    exit /b 1
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%PS1_FILE%" %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [Cipher Agent] Exited with code %EXIT_CODE%.
    echo %CMDCMDLINE% | find /i "/c" >nul 2>&1
    if not errorlevel 1 (
        pause
    )
)

exit /b %EXIT_CODE%
