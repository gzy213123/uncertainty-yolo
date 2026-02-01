# PowerShell script to run test_train_oracle_local.py with correct conda environment
Write-Host "Activating dinov2 conda environment..." -ForegroundColor Green

# Initialize conda
& conda activate dinov2

if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to activate dinov2 environment. Please make sure conda is installed and dinov2 environment exists." -ForegroundColor Red
    exit 1
}

Write-Host "Running test_train_oracle_local.py..." -ForegroundColor Green
python F:\Paper\uncertainty-yolo\test_train_oracle_local.py

Write-Host "Test completed!" -ForegroundColor Green
