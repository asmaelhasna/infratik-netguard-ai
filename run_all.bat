@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo NETGUARD AI - LOCAL PIPELINE TEST
echo ============================================
echo.

python -m ai_engine.generate_sample_data
if errorlevel 1 goto failed

python -m ai_engine.preprocess
if errorlevel 1 goto failed

python -m ai_engine.train_model
if errorlevel 1 goto failed

python -m ai_engine.predictor
if errorlevel 1 goto failed

echo.
echo Menjalankan unit test...
python -m unittest discover -s tests -v
if errorlevel 1 goto failed

echo.
echo SEMUA TAHAP SELESAI.
echo Periksa hasil di ai_engine\reports\predictions.csv
pause
exit /b 0

:failed
echo.
echo Ada tahap yang gagal. Baca pesan error di atas.
pause
exit /b 1
