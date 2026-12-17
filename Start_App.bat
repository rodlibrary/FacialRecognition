@echo off
rem Backup way to start the app. The normal way is to double-click "Start Athlete App.pyw".
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "Start Athlete App.pyw"
    exit /b 0
)
where pyw >nul 2>nul && (start "" pyw "Start Athlete App.pyw" & exit /b 0)
where pythonw >nul 2>nul && (start "" pythonw "Start Athlete App.pyw" & exit /b 0)
echo Python is not installed. Install it from https://www.python.org/downloads/ and try again.
pause
