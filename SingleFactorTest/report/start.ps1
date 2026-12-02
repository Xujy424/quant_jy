param([int]$Port = 8765, [switch]$LocalOnly, [string]$DataRoot = 'Z:/',
      [string]$CertFile = '', [string]$KeyFile = '')
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
Set-Location -LiteralPath $projectRoot
$listenHost = '127.0.0.1'
if (-not $LocalOnly) {
    $listenHost = '0.0.0.0'
    if (-not $env:SINGLE_FACTOR_PASSWORD) {
        $securePassword = Read-Host '设置网页访问密码（本次服务有效）' -AsSecureString
        $credential = New-Object System.Management.Automation.PSCredential('research', $securePassword)
        $env:SINGLE_FACTOR_PASSWORD = $credential.GetNetworkCredential().Password
    }
    Write-Host "公司内网访问：固定IP或主机名:$Port/xujiayi/SingleFactorTest；需允许此端口入站。"
}
$tlsArguments = @()
if ($CertFile -or $KeyFile) {
    if (-not $CertFile -or -not $KeyFile) { throw '需要同时提供 CertFile 和 KeyFile' }
    $tlsArguments = @('--certfile', $CertFile, '--keyfile', $KeyFile)
}
python -m v2.SingleFactorTest.report.web --host $listenHost --port $Port --root $DataRoot @tlsArguments
