$wsh = New-Object -ComObject WScript.Shell
$sc = $wsh.CreateShortcut('C:\Users\jonag\Desktop\BuildMC AI.lnk')
Write-Host 'Target:' $sc.TargetPath
Write-Host 'WorkingDir:' $sc.WorkingDirectory
