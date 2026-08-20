@echo off
setlocal EnableExtensions
chcp 65001 >nul

set "ROOT_DIR=%~dp0"
set "LAUNCHER=%ROOT_DIR%scripts\qc_launcher.py"

if not exist "%LAUNCHER%" (
    echo ERROR: Cannot find "%LAUNCHER%".
    echo Please keep this bat file in the tactile_lerobot project root.
    echo.
    pause
    exit /b 1
)

where py >nul 2>nul
if "%ERRORLEVEL%"=="0" (
    py -3 "%LAUNCHER%"
    exit /b %ERRORLEVEL%
)

where python >nul 2>nul
if "%ERRORLEVEL%"=="0" (
    python "%LAUNCHER%"
    exit /b %ERRORLEVEL%
)

echo ERROR: Python was not found.
echo Install Python, then run this bat file again.
echo.
pause
exit /b 1
