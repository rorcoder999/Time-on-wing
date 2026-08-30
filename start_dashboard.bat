@echo off
rem ===========================================================================
rem  TIME-ON-WING - start the engine condition monitoring dashboard (Windows).
rem
rem  Double-click this file, or run it from a command prompt. On the first run
rem  it builds a virtual environment, installs what the dashboard needs and
rem  fetches the NASA C-MAPSS data set; after that it just starts.
rem
rem  The dashboard reads a completed benchmark run from results\ - it does not
rem  train anything - so PyTorch is not installed here. If you also want to run
rem  the sequence models, use:  .venv\Scripts\pip install -e ".[deep]"
rem ===========================================================================

setlocal EnableExtensions
cd /d "%~dp0"
title TIME-ON-WING dashboard

set "VENV=.venv"
set "VPY=%VENV%\Scripts\python.exe"

rem --- locate a Python interpreter -------------------------------------------
set "PY="
py -3 --version >nul 2>&1
if not errorlevel 1 set "PY=py -3"

if not defined PY (
    python --version >nul 2>&1
    if not errorlevel 1 set "PY=python"
)

if not defined PY (
    echo.
    echo   Python 3.10 or newer was not found on PATH.
    echo   Install it from https://www.python.org/downloads/ and tick
    echo   "Add python.exe to PATH" during setup, then run this file again.
    goto :fail
)

rem --- virtual environment ----------------------------------------------------
if not exist "%VPY%" (
    echo [1/4] Creating virtual environment in %VENV% ...
    %PY% -m venv "%VENV%"
    if errorlevel 1 goto :fail
) else (
    echo [1/4] Virtual environment present.
)

rem --- dependencies -----------------------------------------------------------
"%VPY%" -c "import streamlit, timeonwing" >nul 2>&1
if errorlevel 1 (
    echo [2/4] Installing dependencies. First run only - this takes a few minutes.
    "%VPY%" -m pip install --upgrade pip --quiet
    "%VPY%" -m pip install -e ".[dashboard]"
    if errorlevel 1 goto :fail
) else (
    echo [2/4] Dependencies present.
)

rem --- data set ---------------------------------------------------------------
if not exist "data\raw\train_FD001.txt" (
    echo [3/4] Downloading the NASA C-MAPSS data set ...
    "%VPY%" scripts\download_data.py
    if errorlevel 1 goto :fail
) else (
    echo [3/4] C-MAPSS data present.
)

rem --- run artifacts ----------------------------------------------------------
if not exist "results\runs\benchmark\config.json" (
    echo.
    echo   No run artifacts found in results\runs\benchmark.
    echo   The dashboard displays a completed run; it does not train anything.
    echo   Produce one with these two commands, then start this file again:
    echo.
    echo       .venv\Scripts\python -m timeonwing.experiments.run --config experiments\configs\benchmark.yaml
    echo       .venv\Scripts\python -m timeonwing.experiments.analyse
    echo.
    echo   The full benchmark trains nine models on four subsets and takes
    echo   roughly an hour on four CPU cores.
    goto :fail
)

rem --- launch -----------------------------------------------------------------
echo [4/4] Starting the dashboard at http://localhost:8501
echo       Your browser should open automatically.
echo       Press Ctrl+C in this window to stop it.
echo.
"%VPY%" -m streamlit run timeonwing\dashboard\app.py
if errorlevel 1 goto :fail

endlocal
exit /b 0

:fail
echo.
echo   Startup failed - see the message above.
echo.
pause
endlocal
exit /b 1
