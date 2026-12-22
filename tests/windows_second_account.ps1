# CI only: makes a second Windows account on GitHub's throwaway machine and checks that it can't
# open evsearch's private pipe. It refuses to run anywhere else, because it creates an account.
$ErrorActionPreference = "Stop"
if ($env:GITHUB_ACTIONS -ne "true") { throw "This creates a Windows account, so it only runs on GitHub's machines." }

$pipe = "evsearch-ci-$([guid]::NewGuid().ToString('N'))"
$env:EVSEARCH_PIPE = "\\.\pipe\$pipe"
$work = Join-Path $env:RUNNER_TEMP "second-account"
New-Item -ItemType Directory -Force $work | Out-Null
$server = Start-Process uv -PassThru -NoNewWindow -ArgumentList @(
    "run", "--no-sync", "evsearch", "serve", "--db", "$work\index.db", "--state-dir", "$work\state",
    "--watch-config", "$work\watch.json")

$name = "evsearch-ci-other"
try {
    foreach ($try in 1..90) {
        if ([IO.Directory]::GetFiles("\\.\pipe\") -contains $env:EVSEARCH_PIPE) { break }
        Start-Sleep 1
    }
    # What the other account runs. It says what happened for each way of opening the pipe.
    $probe = "C:\Users\Public\evsearch-probe.ps1"
    @'
param($pipe)
foreach ($direction in "InOut", "In") {
    try {
        $client = New-Object IO.Pipes.NamedPipeClientStream(".", $pipe, [IO.Pipes.PipeDirection]$direction)
        $client.Connect(5000)
        "$direction OPENED"
        $client.Dispose()
    } catch {
        "$direction " + $_.Exception.GetBaseException().GetType().Name
    }
}
'@ | Set-Content $probe

    # This account gets in, so a refusal below is the access list and not a server that isn't there.
    $mine = @(& powershell -NoProfile -ExecutionPolicy Bypass -File $probe $pipe)
    if ($mine[0] -ne "InOut OPENED") { throw "Our own account couldn't open the pipe: $mine" }

    $password = ConvertTo-SecureString "Ev1!$([guid]::NewGuid().ToString('N').Substring(0, 20))" -AsPlainText -Force
    New-LocalUser -Name $name -Password $password | Out-Null
    $credential = New-Object Management.Automation.PSCredential(".\$name", $password)
    $out = "$work\other.txt"
    Start-Process powershell -Credential $credential -WorkingDirectory "C:\Users\Public" -Wait -RedirectStandardOutput $out `
        -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File $probe $pipe"
    $other = @(Get-Content $out)
    Write-Host "The second account got: $($other -join ', ')"
    if ($other.Count -ne 2 -or $other[0] -ne "InOut UnauthorizedAccessException" -or $other[1] -ne "In UnauthorizedAccessException") {
        throw "A second account was not refused as expected."
    }
} finally {
    Remove-LocalUser -Name $name -ErrorAction SilentlyContinue
    & taskkill /T /F /PID $server.Id | Out-Null
}
exit 0
