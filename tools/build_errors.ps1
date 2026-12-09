# build_errors.ps1 -Log <msbuild log> -- print a failed build's compiler and linker
# errors, for the build bats. The log's tail is MSBuild's summary, which after a
# parallel build often names none of them.
param([Parameter(Mandatory = $true)][string]$Log)

$hits = @(Select-String -LiteralPath $Log -Pattern ': (fatal )?error [A-Z]+[0-9]+' -ErrorAction SilentlyContinue)
if ($hits.Count -eq 0) { Write-Host "(no compiler or linker error lines in $Log)"; exit 0 }
Write-Host "--- build errors ($($hits.Count) lines) ---"
# MSBuild repeats each error in its end-of-build summary; print each once.
$hits | ForEach-Object { $_.Line.Trim() } | Select-Object -Unique | Select-Object -First 30 | ForEach-Object { Write-Host $_ }
