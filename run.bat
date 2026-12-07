@echo off
setlocal

cd /d "%~dp0"

set "PYTHON="
set "PYTHON_ARGS="

if exist "%~dp0ingestion\.venv\Scripts\python.exe" (
    "%~dp0ingestion\.venv\Scripts\python.exe" -c "import sys; raise SystemExit(sys.version_info < (3, 12))" >nul 2>&1
    if not errorlevel 1 set "PYTHON=%~dp0ingestion\.venv\Scripts\python.exe"
)

if not defined PYTHON (
    py -3.12 -c "import sys; raise SystemExit(sys.version_info < (3, 12))" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON=py"
        set "PYTHON_ARGS=-3.12"
    )
)

if not defined PYTHON (
    py -3.13 -c "import sys; raise SystemExit(sys.version_info < (3, 12))" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON=py"
        set "PYTHON_ARGS=-3.13"
    )
)

if not defined PYTHON (
    py -3.14 -c "import sys; raise SystemExit(sys.version_info < (3, 12))" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON=py"
        set "PYTHON_ARGS=-3.14"
    )
)

if not defined PYTHON (
    python -c "import sys; raise SystemExit(sys.version_info < (3, 12))" >nul 2>&1
    if not errorlevel 1 set "PYTHON=python"
)

if not defined PYTHON goto :python_missing

if defined PYTHON_ARGS (
    %PYTHON% %PYTHON_ARGS% -c "import uvicorn" >nul 2>&1
) else (
    "%PYTHON%" -c "import uvicorn" >nul 2>&1
)
if errorlevel 1 goto :dependencies_missing

echo Starting Infochat API at http://127.0.0.1:8000
if defined PYTHON_ARGS (
    %PYTHON% %PYTHON_ARGS% -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
) else (
    "%PYTHON%" -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
)

if errorlevel 1 (
    echo.
    echo The API stopped with an error.
    pause
    exit /b 1
)

endlocal
exit /b 0

:python_missing
    echo Python 3.12 or newer was not found. Install it and ensure it is available through py or PATH.
    pause
    exit /b 1

:dependencies_missing
    echo API dependencies are missing. Install them with:
    if defined PYTHON_ARGS (
        echo %PYTHON% %PYTHON_ARGS% -m pip install -r requirements-api.txt
    ) else (
        echo "%PYTHON%" -m pip install -r requirements-api.txt
    )
    pause
    exit /b 1
