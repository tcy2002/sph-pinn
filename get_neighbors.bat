@echo off
setlocal

python -m data.get_neighbors --folder .\data\wcsph\ --h 0.04 --max-neighbors 64
if errorlevel 1 goto :error

python -m data.get_neighbors --folder .\data\wcsph1\ --h 0.04 --max-neighbors 64
if errorlevel 1 goto :error

python -m data.get_neighbors --folder .\data\wcsph2\ --h 0.04 --max-neighbors 64
if errorlevel 1 goto :error

echo All neighbor files generated successfully.
exit /b 0

:error
echo Failed to generate neighbor files.
exit /b 1
