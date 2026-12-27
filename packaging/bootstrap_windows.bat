@echo off
setlocal EnableExtensions
set "HERE=%~dp0"
set "PAYLOAD=%HERE%payload"
if not exist "%PAYLOAD%\install.py" set "PAYLOAD=%HERE%.."

set "CACHE=%LOCALAPPDATA%\DroneDEM\Cache"
if not exist "%CACHE%" mkdir "%CACHE%"

set "PYTHON_RELEASE=20261215"
set "PYTHON_VERSION=3.12.16"
set "ARCHIVE=cpython-%PYTHON_VERSION%+%PYTHON_RELEASE%-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
set "URL=https://github.com/astral-sh/python-build-standalone/releases/download/%PYTHON_RELEASE%/%ARCHIVE%"
set "PYTHON_HOME=%CACHE%\python-%PYTHON_VERSION%"

echo DroneDEM standalone installer
echo This installs a private Python and OpenMVS. conda is not required.
echo.

if not exist "%PYTHON_HOME%\python.exe" (
  echo Downloading Python %PYTHON_VERSION%...
  powershell -NoProfile -Command "Invoke-WebRequest -Uri '%URL%' -OutFile '%CACHE%\%ARCHIVE%'"
  if errorlevel 1 goto :fail
  if exist "%PYTHON_HOME%" rmdir /s /q "%PYTHON_HOME%"
  mkdir "%PYTHON_HOME%"
  tar -xzf "%CACHE%\%ARCHIVE%" -C "%PYTHON_HOME%" --strip-components 1
  if errorlevel 1 goto :fail
)

if "%DRONEDEM_PREFIX%"=="" (
  set "PREFIX=%LOCALAPPDATA%\DroneDEM"
) else (
  set "PREFIX=%DRONEDEM_PREFIX%"
)

echo Installing into %PREFIX%
"%PYTHON_HOME%\python.exe" "%PAYLOAD%\install.py" --standalone --payload "%PAYLOAD%" --prefix "%PREFIX%"
if errorlevel 1 goto :fail

echo.
echo Checking the install...
"%PREFIX%\venv\Scripts\python.exe" "%PREFIX%\app\check_install.py" --prefix "%PREFIX%" --open
if errorlevel 1 goto :fail

echo.
echo DroneDEM is ready. Start it with "%PREFIX%\DroneDEM.bat"
pause
exit /b 0

:fail
echo.
echo The install did not finish. Leave this window open and read the messages above.
pause
exit /b 1
