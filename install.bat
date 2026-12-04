@echo off
echo Installing runtime dependencies...
pip install -r requirements.txt
echo.
echo For lint and tests, also run: pip install -r requirements-dev.txt
echo Installation complete.
pause
