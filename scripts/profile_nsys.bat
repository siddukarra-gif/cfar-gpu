@echo off
rem profile_nsys.bat - Nsight Systems timeline of one CA + OS run (copies and kernels).
rem Run from an x64 Native Tools Command Prompt opened with "Run as administrator".
setlocal
set NSYS=
for /d %%D in ("C:\Program Files\NVIDIA Corporation\Nsight Systems*") do (
  if exist "%%D\target-windows-x64\nsys.exe" set "NSYS=%%D\target-windows-x64\nsys.exe"
)
if "%NSYS%"=="" ( echo Could not find nsys.exe under C:\Program Files\NVIDIA Corporation & exit /b 1 )
echo Using "%NSYS%"
set OUT=C:\Builds\cfar-runs\nsys
if not exist "%OUT%" mkdir "%OUT%"
"%NSYS%" profile --trace=cuda,nvtx --force-overwrite true -o "%OUT%\cfar_2048" ^
  C:\Builds\cfar-gpu\cfar.exe --scenario masking --rows 2048 --cols 2048 --seed 42 --backends cuda,tiled32 --repeat 3 --no-verify --no-images --out "%OUT%\run"
"%NSYS%" stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format table "%OUT%\cfar_2048.nsys-rep" > "%OUT%\nsys_stats.txt"
echo.
echo Timeline: %OUT%\cfar_2048.nsys-rep   (open it in Nsight Systems for a screenshot)
echo Summary:  %OUT%\nsys_stats.txt
endlocal
