@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1

set "IW3_PYTHON=python.exe"
if exist "venv\Scripts\python.exe" set "IW3_PYTHON=%CD%\venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "IW3_PYTHON=%CD%\.venv\Scripts\python.exe"

"%IW3_PYTHON%" -m iw3.gui %*
set "IW3_EXIT_CODE=%ERRORLEVEL%"
popd
if not "%IW3_EXIT_CODE%"=="0" pause
exit /b %IW3_EXIT_CODE%
