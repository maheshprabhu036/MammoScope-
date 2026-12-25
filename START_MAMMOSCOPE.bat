@echo off
title MammoScope - Starting...
echo.
echo  =======================================
echo   MammoScope - Breast Analysis Tool
echo  =======================================
echo.
echo  Installing dependencies (first time only)...
pip install fastapi uvicorn python-multipart ultralytics segmentation-models-pytorch torch opencv-python matplotlib
echo.
echo  Starting MammoScope server...
echo.
echo  ============================================
echo   Open this link in your browser:
echo   http://localhost:8000
echo  ============================================
echo.
cd /d "%~dp0backend"
python -m uvicorn main:app --port 8000
pause
