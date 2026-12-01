@echo off
set PYTHON_PATH="C:\Users\suraj\AppData\Local\Python\bin\python.exe"
if not exist %PYTHON_PATH% (
    set PYTHON_PATH=python
)

echo ===================================================
echo Starting Car Price Prediction App...
echo Using Python: %PYTHON_PATH%
echo ===================================================

%PYTHON_PATH% -m streamlit run src/app.py

if %ERRORLEVEL% neq 0 (
    echo.
    echo Failed to start the app. Make sure you ran install.bat first.
)
pause
