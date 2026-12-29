@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE="
if defined KEIRIN_PYTHON if exist "%KEIRIN_PYTHON%" set "PYTHON_EXE=%KEIRIN_PYTHON%"
if not defined PYTHON_EXE if exist ".venv\Scripts\python.exe" set "PYTHON_EXE=.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "venv\Scripts\python.exe" set "PYTHON_EXE=venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "%USERPROFILE%\Desktop\to win\venv\Scripts\python.exe" set "PYTHON_EXE=%USERPROFILE%\Desktop\to win\venv\Scripts\python.exe"

if defined PYTHON_EXE (
    echo [KeirinTracker] Using Python: "%PYTHON_EXE%"
    "%PYTHON_EXE%" main.py
    goto :done
)

py -3 --version >nul 2>&1
if %errorlevel%==0 (
    py -3 main.py
    goto :done
)

python --version >nul 2>&1
if %errorlevel%==0 (
    python main.py
    goto :done
)

echo [ERROR] Python 3 not found.
echo Please create a .venv in this folder or set KEIRIN_PYTHON to your python.exe path.
:done
pause
