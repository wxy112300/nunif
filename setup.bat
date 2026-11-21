@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1

where git.exe >nul 2>&1
if errorlevel 1 (
    echo Git for Windows must be installed and available on PATH.
    goto :failed
)

set "IW3_PYTHON=.venv\Scripts\python.exe"
set "IW3_CHECK_VERSION=import sys; sys.exit(not (sys.version_info >= (3, 12) and sys.maxsize > 2**32))"
if exist "%IW3_PYTHON%" goto :install

echo Creating .venv...
py -3.12 -I -c "%IW3_CHECK_VERSION%" >nul 2>&1
if not errorlevel 1 (
    py -3.12 -Im venv .venv || goto :failed
) else (
    python.exe -I -c "%IW3_CHECK_VERSION%" >nul 2>&1
    if errorlevel 1 (
        echo Install 64-bit Python 3.12 or newer before running setup.
        goto :failed
    )
    python.exe -Im venv .venv || goto :failed
)

:install
"%IW3_PYTHON%" -I -c "%IW3_CHECK_VERSION%"
if errorlevel 1 (
    echo The existing .venv needs 64-bit Python 3.12 or newer.
    goto :failed
)

"%IW3_PYTHON%" -Im pip --version >nul 2>&1
if errorlevel 1 "%IW3_PYTHON%" -Im ensurepip || goto :failed

echo Installing PyTorch and CUDA dependencies...
"%IW3_PYTHON%" -Im pip --require-virtualenv install -r requirements-torch.txt || goto :failed

echo Installing iw3 GUI and Depth Pro 2 dependencies...
"%IW3_PYTHON%" -Im pip --require-virtualenv install -r requirements.txt -r requirements-gui.txt -r requirements-depth-pro-2.txt || goto :failed

"%IW3_PYTHON%" -Im pip --require-virtualenv check || goto :failed
echo Setup complete. Double-click iw3-gui.bat to launch iw3.
popd
pause
exit /b 0

:failed
echo Setup failed. Review the messages above before running setup.bat again.
popd
pause
exit /b 1
