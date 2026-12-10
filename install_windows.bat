@echo off
setlocal DisableDelayedExpansion
set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

rem -- Step 1: Use a pre-built installer executable if one is present --------
set "EXE_FOUND="
for %%F in (
    chart-analysis-installer-windows.exe
    chart-analysis-installer-windows-amd64.exe
    chart-analysis-installer-windows-x86_64.exe
    chart-analysis-installer-windows-arm64.exe
    chart-analysis-installer.exe
) do (
    if exist "%%~fF" (
        set "EXE_FOUND=%%~fF"
        goto :run_prebuilt_exe
    )
)

rem -- Step 2: Locate a Python 3 interpreter --------------------------------
set "PYTHON_EXE="
set "PYTHON_ARGS="

rem 2a. Try the Windows py launcher (most reliable when installed from python.org)
where py >nul 2>&1
if errorlevel 1 goto :try_python_cmd
py -3 --version >nul 2>&1
if errorlevel 1 goto :try_python_cmd
set "PYTHON_EXE=py"
set "PYTHON_ARGS=-3"
goto :run_installer

:try_python_cmd
rem 2b. Try plain 'python' (skips Microsoft Store stub because --version fails on it)
where python >nul 2>&1
if errorlevel 1 goto :try_python3_cmd
python --version >nul 2>&1
if errorlevel 1 goto :try_python3_cmd
set "PYTHON_EXE=python"
goto :run_installer

:try_python3_cmd
rem 2c. Try 'python3'
where python3 >nul 2>&1
if errorlevel 1 goto :try_common_paths
python3 --version >nul 2>&1
if errorlevel 1 goto :try_common_paths
set "PYTHON_EXE=python3"
goto :run_installer

:try_common_paths
rem 2d. Search common python.org install locations (prefer 3.11, 3.12, 3.10 before 3.13)
for %%V in (311 312 310 313) do (
    for %%D in (
        "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
        "%APPDATA%\Python\Python%%V\python.exe"
        "C:\Python%%V\python.exe"
        "%ProgramFiles%\Python%%V\python.exe"
        "%ProgramFiles(x86)%\Python%%V\python.exe"
    ) do (
        if not defined PYTHON_EXE (
            if exist %%D (
                set "PYTHON_EXE=%%~D"
            )
        )
    )
)

if defined PYTHON_EXE goto :run_installer

rem -- No Python found ------------------------------------------------------
echo.
echo [ERROR] Python 3 was not found on this computer.
echo.
echo  Please install Python 3.11 or 3.12 from:
echo    https://www.python.org/downloads/windows/
echo.
echo  IMPORTANT: On the installer screen, tick the box:
echo    "Add Python to PATH" / "Add python.exe to PATH"
echo  Then close this window and run install_windows.bat again.
echo.
pause
exit /b 1

:run_prebuilt_exe
"%EXE_FOUND%" %*
set "EXE_EXIT=%ERRORLEVEL%"
if %EXE_EXIT% NEQ 0 (
    echo.
    echo [ERROR] Installer exited with code %EXE_EXIT%.
    echo         See the messages above for details.
    echo.
    pause
)
exit /b %EXE_EXIT%

:run_installer
setlocal EnableDelayedExpansion

rem -- Step 3: Check for Visual C++ 2022 Redistributable --------------------
rem onnxruntime 1.21+ requires it. Without it the app crashes with
rem "ImportError: DLL load failed" on startup.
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

if "!VCRT_OK!" == "0" (
    echo.
    echo  [NOTICE] Microsoft Visual C++ 2022 Redistributable not detected.
    echo  onnxruntime 1.21+ requires it to run on Windows.
    echo.
    echo  Would you like to open the download page now?
    echo    Y = open https://aka.ms/vs/17/release/vc_redist.x64.exe in browser
    echo    N = continue without it ^(app may crash on first run^)
    echo.
    set /p VCRT_CHOICE="Your choice [Y/N]: "
    if /i "!VCRT_CHOICE!" == "Y" (
        start "" "https://aka.ms/vs/17/release/vc_redist.x64.exe"
        echo.
        echo  Download started. Install the Redistributable, then run install_windows.bat again.
        echo.
        pause
        exit /b 0
    )
    echo  Continuing without VC++ 2022 Redistributable...
    echo.
)

rem -- Step 4: Run the installer --------------------------------------------
echo Using Python: "!PYTHON_EXE!" !PYTHON_ARGS!
"!PYTHON_EXE!" !PYTHON_ARGS! install.py %*
set "INSTALL_EXIT=!ERRORLEVEL!"
if !INSTALL_EXIT! NEQ 0 (
    echo.
    echo [ERROR] Installation failed with exit code !INSTALL_EXIT!.
    echo         See the messages above for details.
    echo.
    pause
)
exit /b !INSTALL_EXIT!
