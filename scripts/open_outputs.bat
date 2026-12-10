@echo off
rem open_outputs.bat - opens the folders where the project writes its results.
rem Usage (from the project folder):   scripts\open_outputs.bat  [run-folder-name]
rem   e.g. scripts\open_outputs.bat masking_s42   -> also opens that run's overlay pictures
set RUNS=C:\Builds\cfar-runs
if not "%~1"=="" (
  if exist "%RUNS%\%~1\overlay_ca.bmp" start "" "%RUNS%\%~1\overlay_ca.bmp"
  if exist "%RUNS%\%~1\overlay_os.bmp" start "" "%RUNS%\%~1\overlay_os.bmp"
  start "" explorer "%RUNS%\%~1"
  exit /b 0
)
start "" explorer "%RUNS%"
if exist "%~dp0..\results\figures" start "" explorer "%~dp0..\results\figures"
