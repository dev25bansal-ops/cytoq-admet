$os = Get-CimInstance Win32_OperatingSystem
$freeGB = [math]::Round($os.FreePhysicalMemory / 1MB, 1)
$totalGB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 1)
Write-Output ("RAM free={0} GB total={1} GB" -f $freeGB, $totalGB)
$spin = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB
Write-Output ("Physical={0:N1} GB" -f $spin)