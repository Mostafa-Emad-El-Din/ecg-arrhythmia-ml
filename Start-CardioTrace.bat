@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto dependencies
py -3.12 -m venv .venv
if errorlevel 1 (
    echo Install Python 3.12 with the Python launcher and try again.
    goto failed
)
:dependencies
if exist ".venv\cardiotrace-ready" goto start
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo installed > ".venv\cardiotrace-ready"
:start
".venv\Scripts\python.exe" -m streamlit run app\Home.py --server.address localhost --browser.gatherUsageStats false
if errorlevel 1 goto failed
exit /b 0
:failed
pause
exit /b 1
