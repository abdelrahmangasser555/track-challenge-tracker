@echo off
cd /d "%~dp0"
where py >nul 2>&1 && py run_dashboard.py %* && exit /b %ERRORLEVEL%
where python >nul 2>&1 && python run_dashboard.py %* && exit /b %ERRORLEVEL%
echo Python 3.10+ not found. Install from https://www.python.org/downloads/
exit /b 1