@echo off
rem ---------------------------------------------------------------------------
rem run_windows.bat -- Windows launcher for the Chart Analysis GUI
rem
rem Double-click this file (or run it from a Command Prompt) to start the app.
rem
rem The script:
rem   1. Changes to the project root (wherever this .bat file lives).
rem   2. Locates the virtual environment created by install_windows.bat.
rem   3. Activates PATH/VIRTUAL_ENV directly without calling activate.bat.
rem   4. Logs launcher diagnostics and Python stdout/stderr to windows_launch.log.
rem   5. Launches src\main_modern.py using the venv python.exe directly.
rem ---------------------------------------------------------------------------

setlocal DisableDelayedExpansion
set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

set "VENV_DIR=%SCRIPT_DIR%.venv"
set "VENV_DIR_ALT=%SCRIPT_DIR%venv"
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "VENV_PYTHON_ALT=%VENV_DIR_ALT%\Scripts\python.exe"
set "LOG_FILE=%SCRIPT_DIR%windows_launch.log"

setlocal EnableDelayedExpansion

> "!LOG_FILE!" 2>nul echo [launcher] Plot-in Windows launcher started !DATE! !TIME!
if !ERRORLEVEL! NEQ 0 (
    set "LOG_FILE=!TEMP!\plotin_windows_launch.log"
    > "!LOG_FILE!" 2>nul echo [launcher] Plot-in Windows launcher started !DATE! !TIME!
)
>> "!LOG_FILE!" echo [launcher] Working dir: !CD!

rem Fall back to plain 'venv' folder if '.venv' is absent (legacy / manual installs)
if not exist "!VENV_PYTHON!" (
    if exist "!VENV_PYTHON_ALT!" (
        set "VENV_DIR=!VENV_DIR_ALT!"
        set "VENV_PYTHON=!VENV_PYTHON_ALT!"
    )
)

rem -- Check the venv python.exe exists -------------------------------------
rem Do NOT fall back to bare 'python' -- on many Windows systems that resolves
rem to the Microsoft Store stub which prints "Python was not found" and exits.
if not exist "!VENV_PYTHON!" (
    >> "!LOG_FILE!" echo [launcher] ERROR: python.exe not found at !VENV_PYTHON!
    echo.
    echo  ERROR: Virtual environment or python.exe not found.
    echo.
    echo  Expected location: !VENV_PYTHON!
    echo.
    echo  Please run the installer first:
    echo    install_windows.bat
    echo.
    echo  If you already ran the installer and still see this message,
    echo  make sure you are running this file from the Plot-in folder.
    echo.
    pause
    exit /b 1
)

rem -- Activate venv directly (sets PATH, VIRTUAL_ENV without activate.bat) -
if not defined VIRTUAL_ENV (
    set "VIRTUAL_ENV=!VENV_DIR!"
    set "PATH=!VENV_DIR!\Scripts;!PATH!"
    echo -- Activated: !VENV_DIR!
    >> "!LOG_FILE!" echo [launcher] Activated: !VENV_DIR!
) else (
    echo -- Virtual environment already active: !VIRTUAL_ENV!
    >> "!LOG_FILE!" echo [launcher] Virtual environment already active: !VIRTUAL_ENV!
)

"!VENV_PYTHON!" --version >> "!LOG_FILE!" 2>&1

rem -- Check for Visual C++ 2022 Redistributable --------------------------
rem onnxruntime 1.21+ requires it; without it Python raises:
rem   ImportError: DLL load failed while importing onnxruntime_pybind11_state
set "VCRT_OK=0"
set "VCRT_VER="
reg query "HKLM\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64" /v Version >nul 2>&1
if !ERRORLEVEL! EQU 0 (
    for /f "tokens=3" %%V in ('reg query "HKLM\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64" /v Version 2^>nul ^| findstr /i "Version"') do (
        set "VCRT_VER=%%V"
    )
)
if defined VCRT_VER (
    set "VCRT_VER=!VCRT_VER:v=!"
    for /f "tokens=1,2 delims=." %%A in ("!VCRT_VER!") do (
        if not "%%B"=="" (
            if %%A GEQ 15 set "VCRT_OK=1"
            if %%A EQU 14 if %%B GEQ 30 set "VCRT_OK=1"
        )
    )
)
>> "!LOG_FILE!" echo [launcher] VCRT_VER=!VCRT_VER! VCRT_OK=!VCRT_OK!
if "!VCRT_OK!" == "0" (
    >> "!LOG_FILE!" echo [launcher] ERROR: Visual C++ 2022 Redistributable not detected
    echo.
    echo  [ERROR] Microsoft Visual C++ 2022 Redistributable is not installed.
    echo  onnxruntime 1.21+ requires it. The app will crash without it.
    echo.
    echo  Download and install it from:
    echo    https://aka.ms/vs/17/release/vc_redist.x64.exe
    echo.
    echo  After installing, run this file again.
    echo.
    pause
    exit /b 1
)

rem -- Check that PyQt6 is available in the venv ----------------------------
rem If the installer's pip batch was interrupted, PyQt6 may be missing
rem even though the venv exists. Attempt a quick fix.
"!VENV_PYTHON!" -c "import PyQt6" >> "!LOG_FILE!" 2>&1
if !ERRORLEVEL! NEQ 0 (
    >> "!LOG_FILE!" echo [launcher] PyQt6 missing; attempting pip install
    echo.
    echo  [NOTICE] PyQt6 is not installed in the virtual environment.
    echo  Attempting to install it now...
    echo.
    "!VENV_PYTHON!" -m pip install PyQt6==6.6.1 PyQt6-Qt6==6.6.1 PyQt6-sip==13.6.0 >> "!LOG_FILE!" 2>&1
    if !ERRORLEVEL! NEQ 0 (
        >> "!LOG_FILE!" echo [launcher] ERROR: Failed to install PyQt6
        echo.
        echo  [ERROR] Failed to install PyQt6.
        echo  Try running install_windows.bat again, or install manually:
        echo    "!VENV_PYTHON!" -m pip install PyQt6==6.6.1
        echo.
        pause
        exit /b 1
    )
    >> "!LOG_FILE!" echo [launcher] PyQt6 installed successfully
    echo  PyQt6 installed successfully.
    echo.
)

rem -- Launch the application -----------------------------------------------
set "PYTHONFAULTHANDLER=1"
set "PYTHONUNBUFFERED=1"
echo -- Starting Chart Analysis GUI...
echo -- Log file: !LOG_FILE!
>> "!LOG_FILE!" echo [launcher] Launching src\main_modern.py
"!VENV_PYTHON!" -X faulthandler src\main_modern.py %* >> "!LOG_FILE!" 2>&1
set "APP_EXIT=!ERRORLEVEL!"
>> "!LOG_FILE!" echo [launcher] Exit code: !APP_EXIT!

if !APP_EXIT! NEQ 0 (
    echo.
    echo  The application exited with error code !APP_EXIT!.
    echo  Full log saved to: !LOG_FILE!
    echo.
    if exist "!LOG_FILE!" type "!LOG_FILE!"
    echo.
    pause
)
exit /b !APP_EXIT!
