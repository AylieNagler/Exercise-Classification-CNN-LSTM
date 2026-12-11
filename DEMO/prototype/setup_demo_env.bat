@echo off
REM Aylie Lapierre Nagler
REM Student #: 0439007
REM COMP-3704
REM Project 4 - AI Personal Trainer (prototype app)
REM 2026-12-03
REM
REM Sets up the demo environment. Run it from the Anaconda Prompt:
REM     cd "...\DEMO\prototype"
REM     setup_demo_env.bat

REM Work from the folder this script is in
cd /d "%~dp0"

REM Create a separate Python 3.12 environment for the demo
call conda create -y -n trainer-demo python=3.12
if errorlevel 1 goto failed
call conda activate trainer-demo
if errorlevel 1 goto failed

REM Install TensorFlow, MediaPipe, PySide6 and OpenCV
python -m pip install --upgrade pip
python -m pip install -r requirements-demo.txt
if errorlevel 1 goto failed

REM Download the MediaPipe pose model once
if not exist models mkdir models
if not exist models\pose_landmarker_lite.task curl -L -o models\pose_landmarker_lite.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
if errorlevel 1 goto failed

REM Check the tally and rep rules
python -m pytest -q tests
if errorlevel 1 goto failed

echo.
echo Setup done. To start the app:
echo     conda activate trainer-demo
echo     python app.py
goto end

:failed
echo.
echo Setup stopped at the step above. Copy the error and send it to Aylie.

:end
