@echo off
title SmartTraffic Server
cd /d "%~dp0ai"

echo ================================================
echo   SmartTraffic AI Server
echo   Dashboard : http://localhost:8000
echo   Dung Ctrl+C de dung server
echo ================================================
echo.

python server.py
pause
