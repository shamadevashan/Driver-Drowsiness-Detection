@echo off
cd /d "%~dp0"
echo Starting Driver Drowsiness Detection...
py -3.10 detector.py
pause
