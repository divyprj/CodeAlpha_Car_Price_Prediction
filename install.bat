@echo off
set PYTHON_PATH="C:\Users\suraj\AppData\Local\Python\bin\python.exe"
if not exist %PYTHON_PATH% (
    set PYTHON_PATH=python
)

echo ===================================================
echo Installing dependencies for Car Price Prediction...
echo Using Python: %PYTHON_PATH%
echo ===================================================

%PYTHON_PATH% -m pip install -r requirements.txt
%PYTHON_PATH% -m pip install pytest

if %ERRORLEVEL% neq 0 (
    echo.
    echo Installation failed! Please check if Python is installed and accessible.
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo ===================================================
echo Fetching dataset...
echo ===================================================
%PYTHON_PATH% src/download_data.py

if %ERRORLEVEL% neq 0 (
    echo.
    echo Dataset download failed!
) else (
    echo.
    echo Setup completed successfully.
)
pause
