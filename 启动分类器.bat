@echo off
cd /d "%~dp0"
where python >nul 2>nul
if %errorlevel%==0 (
    python 4.classifier_ui.py
) else (
    py 4.classifier_ui.py
)
if errorlevel 1 pause
