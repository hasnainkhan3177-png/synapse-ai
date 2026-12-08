@echo off
title Subject Notes Assistant
echo ========================================================
echo   Starting Subject Notes Assistant (Local-First AI)
echo ========================================================
cd /d "%~dp0"

if exist ".\venv\Scripts\python.exe" (
    echo Using local virtual environment...
    .\venv\Scripts\python.exe app.py
) else (
    echo Local virtual environment not found, trying system Python...
    python app.py
)

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Server exited with error code %ERRORLEVEL%.
    pause
)
