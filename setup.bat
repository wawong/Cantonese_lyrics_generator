@echo off
rem Create .venv, install CUDA PyTorch + requirements.txt, then run the GPU check.
rem
rem Usage:
rem   setup.bat              download packages from the internet
rem   setup.bat E:\wheels    install offline from a folder of downloaded wheels
rem
rem Pick a different PyTorch CUDA build (default cu128):
rem   set TORCH_CUDA=cu129
rem   setup.bat
rem Only register songs into the database (no PyTorch, a few MB):
rem   set TORCH_CUDA=none
rem   setup.bat

setlocal
cd /d "%~dp0"
if not defined TORCH_CUDA set "TORCH_CUDA=cu128"
set "WHEELS=%~1"
set "PY=.venv\Scripts\python.exe"

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python not found on PATH. Install Python 3.11+ from python.org.
  exit /b 1
)

rem Reuse .venv only if it is healthy (a failed earlier attempt may have left no pip).
if exist "%PY%" (
  "%PY%" -m pip --version >nul 2>nul
  if not errorlevel 1 goto install
)
if exist .venv rmdir /s /q .venv
echo Creating virtual environment in .venv ...
python -m venv .venv
if errorlevel 1 (
  if exist .venv rmdir /s /q .venv
  echo [ERROR] Could not create the virtual environment.
  exit /b 1
)

:install
if /i not "%TORCH_CUDA%"=="none" goto full
echo Installing requirements-lite.txt [register-only, no PyTorch] ...
"%PY%" -m pip install -r requirements-lite.txt
if errorlevel 1 goto fail
echo.
echo Setup complete [lite]. You can run: prepare_data.py --stage register, songdb.py
exit /b 0

:full
if defined WHEELS goto offline

echo Installing PyTorch [%TORCH_CUDA%] ...
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto fail
"%PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/%TORCH_CUDA%
if errorlevel 1 goto fail
echo Installing requirements-lite.txt [database essentials] ...
"%PY%" -m pip install -r requirements-lite.txt
if errorlevel 1 goto fail
echo Installing requirements.txt ...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto fail
goto check

:offline
echo Installing offline from %WHEELS% ...
"%PY%" -m pip install --no-index --find-links "%WHEELS%" torch torchaudio -r requirements.txt
if errorlevel 1 goto fail

:check
echo.
if /i "%TORCH_CUDA%"=="cpu" (
  echo CPU-only install: skipping the GPU check. Data prep works, slowly; training needs a GPU.
  goto done
)
"%PY%" check_gpu.py --quick
if errorlevel 1 exit /b 1
:done
echo.
echo Setup complete. To use the environment in this window, run:
echo   .venv\Scripts\activate
exit /b 0

:fail
echo.
echo [ERROR] Installation failed. See the messages above.
exit /b 1
