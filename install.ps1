Write-Host "Installing runtime dependencies..." -ForegroundColor Green
pip install -r requirements.txt
Write-Host ""
Write-Host "For lint and tests, also run: pip install -r requirements-dev.txt" -ForegroundColor Yellow
Write-Host "Installation complete." -ForegroundColor Green
