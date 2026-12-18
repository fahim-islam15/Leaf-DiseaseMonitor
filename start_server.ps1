# Starts the leaf disease server on this PC for the ESP32 (port 8000, all network interfaces).
$env:API_KEY = (Get-Content "$PSScriptRoot\api_key.txt" -Raw).Trim()
Set-Location "$PSScriptRoot\server"
& "$PSScriptRoot\env\Scripts\python.exe" -m uvicorn app:app --host 0.0.0.0 --port 8000
