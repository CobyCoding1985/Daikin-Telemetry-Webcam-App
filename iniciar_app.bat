@echo off
REM Double-click to open the telemetry analysis app in the browser.
REM Keep this window open while you use the app (closing it stops the app).
cd /d "%~dp0"
title Telemetry app

if not exist "app.py" (
    echo ERROR: app.py is not in this folder: %CD%
    echo Put iniciar_app.bat in the same folder as app.py.
    goto :end
)

REM 1) Python environment (venv) - created once
if not exist "venv\Scripts\python.exe" (
    echo Creating the Python environment, first run only...
    py -3 -m venv venv 2>nul || python -m venv venv
)
if not exist "venv\Scripts\python.exe" (
    echo ERROR: could not create the environment. Is Python installed?
    echo Install it from python.org and tick "Add python.exe to PATH".
    goto :end
)

REM 2) Libraries - checked EVERY time, installed only if one is missing
"venv\Scripts\python.exe" -c "import streamlit, pandas, numpy, plotly, PIL, imageio_ffmpeg" 2>nul
if errorlevel 1 (
    echo Installing the libraries, needs internet, 1-3 minutes...
    "venv\Scripts\python.exe" -m pip install --upgrade pip
    "venv\Scripts\python.exe" -m pip install -r requirements.txt
    "venv\Scripts\python.exe" -c "import streamlit, pandas, numpy, plotly, PIL, imageio_ffmpeg"
    if errorlevel 1 (
        echo.
        echo ERROR: the libraries could not be installed - see the messages above.
        echo Check the internet connection and run this file again.
        goto :end
    )
)

REM 3) Start the app. The browser opens by itself when it is ready.
echo.
echo Starting the app... wait for the line "Local URL: http://localhost:85xx"
echo and use THAT address - if 8501 is busy Streamlit uses 8502, 8503...
echo.
"venv\Scripts\python.exe" -m streamlit run app.py --server.headless false
echo.
echo The app stopped. If there is an error above, send a screenshot of this window.

:end
echo.
pause
