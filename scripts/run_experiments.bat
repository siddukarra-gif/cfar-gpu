@echo off
rem ======================================================================
rem run_experiments.bat - runs all experiments for the CFAR GPU project.
rem Results go to C:\Builds\cfar-runs\exp\*.csv  (console output -> log.txt)
rem Run from an x64 Native Tools Command Prompt:
rem    scripts\run_experiments.bat
rem Expected time: about 15-25 minutes. Plug the laptop in (battery mode
rem slows the GPU and CPU and makes timings inconsistent).
rem ======================================================================
setlocal
set EXE=C:\Builds\cfar-gpu\cfar.exe
set OUT=C:\Builds\cfar-runs\exp
set TMP_OUT=%OUT%\last_run
if not exist "%EXE%" ( echo Cannot find %EXE% - build the project first. & exit /b 1 )
if exist "%OUT%" rmdir /s /q "%OUT%"
mkdir "%OUT%"
set LOG=%OUT%\log.txt
echo Experiment log > "%LOG%"
"%EXE%" --scenario noise --rows 64 --cols 64 --backends cuda --cfar ca --no-images --out "%TMP_OUT%" --csv "%OUT%\scratch.csv" --quality-csv "%OUT%\scratch_q.csv" >> "%LOG%"

rem ---------------------------------------------------------------- E1: scaling
rem Research question A: at what map size does the GPU win, copies included?
echo [E1] Map-size scaling: all backends, CA and OS ...
for %%S in (256 512 1024 2048) do (
  echo      %%S x %%S
  "%EXE%" --scenario noise --rows %%S --cols %%S --seed 1 --backends seq,omp,cuda,tiled16,tiled32 --repeat 5 --no-images --out "%TMP_OUT%" --csv "%OUT%\e1_scaling.csv" --quality-csv "%OUT%\scratch_q.csv" >> "%LOG%"
)
echo      4096 x 4096 (GPU + OpenMP, verified against the CPU reference)
"%EXE%" --scenario noise --rows 4096 --cols 4096 --seed 1 --backends omp,cuda,tiled16,tiled32 --repeat 10 --no-images --out "%TMP_OUT%" --csv "%OUT%\e1_scaling.csv" --quality-csv "%OUT%\scratch_q.csv" >> "%LOG%"
echo      4096 x 4096 (sequential, 1 timed run - slow)
"%EXE%" --scenario noise --rows 4096 --cols 4096 --seed 1 --backends seq --repeat 1 --no-verify --no-images --out "%TMP_OUT%" --csv "%OUT%\e1_scaling.csv" --quality-csv "%OUT%\scratch_q.csv" >> "%LOG%"
echo      8192 x 8192 (GPU + OpenMP only)
"%EXE%" --scenario noise --rows 8192 --cols 8192 --seed 1 --backends omp,cuda,tiled16,tiled32 --repeat 5 --no-verify --no-images --out "%TMP_OUT%" --csv "%OUT%\e1_scaling.csv" --quality-csv "%OUT%\scratch_q.csv" >> "%LOG%"

rem ---------------------------------------------------------------- E2: OpenMP threads
echo [E2] OpenMP thread scaling at 2048 x 2048 ...
for %%T in (1 2 4 8 16) do (
  echo      %%T threads
  "%EXE%" --scenario noise --rows 2048 --cols 2048 --seed 1 --threads %%T --backends omp --repeat 3 --no-verify --no-images --out "%TMP_OUT%" --csv "%OUT%\e2_threads.csv" --quality-csv "%OUT%\scratch_q.csv" >> "%LOG%"
)

rem ---------------------------------------------------------------- E3: false-alarm rate
rem Does the measured Pfa match the design Pfa? (calibration check)
echo [E3] False-alarm rate vs design Pfa ...
for %%P in (1e-2 1e-3 1e-4) do (
  for /L %%s in (1,1,5) do (
    "%EXE%" --scenario noise --rows 2048 --cols 2048 --seed %%s --pfa %%P --backends cuda --no-verify --no-images --out "%TMP_OUT%" --csv "%OUT%\scratch.csv" --quality-csv "%OUT%\e3_pfa.csv" >> "%LOG%"
  )
)

rem ---------------------------------------------------------------- E4: detection vs SNR
rem Research question B: CA vs OS detection probability in clean noise.
echo [E4] Detection probability vs SNR ...
for /L %%s in (1,1,10) do (
  "%EXE%" --scenario isolated --rows 1024 --cols 1024 --seed %%s --iso-snr-start 4 --iso-snr-step 0.5 --iso-snr-count 17 --backends cuda --no-verify --no-images --out "%TMP_OUT%" --csv "%OUT%\scratch.csv" --quality-csv "%OUT%\e4_snr.csv" >> "%LOG%"
)

rem ---------------------------------------------------------------- E5: masking
echo [E5] Masking vs distance to the strong target ...
for /L %%o in (1,1,7) do (
  for /L %%s in (1,1,5) do (
    "%EXE%" --scenario masking --rows 1024 --cols 1024 --seed %%s --mask-offset %%o --backends cuda --no-verify --no-images --out "%TMP_OUT%" --csv "%OUT%\scratch.csv" --quality-csv "%OUT%\e5_masking.csv" >> "%LOG%"
  )
)

rem ---------------------------------------------------------------- E6: clutter edge
echo [E6] Clutter edge vs clutter strength (CNR) ...
for %%C in (0 5 10 15 20 25) do (
  for /L %%s in (1,1,5) do (
    "%EXE%" --scenario clutter --rows 1024 --cols 1024 --seed %%s --cnr %%C --backends cuda --no-verify --no-images --out "%TMP_OUT%" --csv "%OUT%\scratch.csv" --quality-csv "%OUT%\e6_clutter.csv" >> "%LOG%"
  )
)

del "%OUT%\scratch.csv" "%OUT%\scratch_q.csv" 2>nul
echo.
echo Done. Results in %OUT%:
dir /b "%OUT%\*.csv"
endlocal
