$ErrorActionPreference = 'Continue'

$root = 'C:\lora训练炉'
$tmp  = Join-Path $root '.collab\tmp'
$doneFlag = Join-Path $tmp 'sdxl3_queue.finished'
$log = Join-Path $tmp 'queue_sdxl3.log'

function Log([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Add-Content -LiteralPath $log -Value $line -Encoding utf8
}

function Get-OutputName([string]$merged) {
    $line = Select-String -LiteralPath $merged -Pattern '^\s*output_name\s*=\s*"([^"]+)"' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($line) { return $line.Matches[0].Groups[1].Value }
    return $null
}

function Get-LatestState([string]$outDir, [string]$name) {
    $states = @(Get-ChildItem -LiteralPath $outDir -Directory -Filter "$name-*-state" -ErrorAction SilentlyContinue)
    if ($states.Count -eq 0) { return $null }
    return ($states | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
}

function Wait-JobPythonGone([string]$jobName) {
    for ($i = 0; $i -lt 24; $i++) {
        $p = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -like '*sdxl_train_network*' -and $_.CommandLine -like "*training-ui\jobs\$jobName\*" })
        if ($p.Count -eq 0) { return $true }
        Start-Sleep -Seconds 5
    }
    return $false
}

if (Test-Path -LiteralPath $doneFlag) { exit 0 }

$animaOut = Join-Path $root 'training-ui\jobs\墨中梦Anima\output'
Log '==== 队列启动，等待墨中梦 Anima 跑满 8 轮 ===='

while ($true) {
    $proc = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like '*anima_train_network*' }
    $finished = Test-Path -LiteralPath (Join-Path $animaOut 'mzm_anima-000008.safetensors')
    if (-not $proc -and $finished) { break }
    Start-Sleep -Seconds 300
}

Log 'Anima 已完成，开始串行跑五个 SDXL LoRA'

$jobs = @('空调', '雏乃', '月狐娘', '薇', '夜哀乐')
$maxAttempts = 3

foreach ($j in $jobs) {
    $jobDir  = Join-Path $root "training-ui\jobs\$j"
    $launch  = Join-Path $jobDir 'launch_command.ps1'
    $merged  = Join-Path $jobDir '_merged_config.toml'
    $outDir  = Join-Path $jobDir 'output'
    $outName = Get-OutputName $merged
    if (-not $outName) {
        Log "$j 读不到 output_name，跳过"
        continue
    }
    $finalModel = Join-Path $outDir ($outName + '.safetensors')

    if (Test-Path -LiteralPath $finalModel) {
        Log "$j 已有最终模型，跳过"
        continue
    }

    for ($a = 1; $a -le $maxAttempts; $a++) {
        $runScript = $launch
        if ($a -gt 1) {
            $st = Get-LatestState $outDir $outName
            if ($st) {
                $runScript = Join-Path $tmp ("retry_{0}_{1}.ps1" -f $j, $a)
                $body = (Get-Content -LiteralPath $launch -Raw -Encoding UTF8).TrimEnd()
                $body = $body + ' --resume="' + $st + '"'
                Set-Content -LiteralPath $runScript -Value $body -Encoding utf8BOM
                Log ("{0} 第 {1} 次尝试：从断点续跑 {2}" -f $j, $a, $st)
            } else {
                Log ("{0} 第 {1} 次尝试：无可用断点，按原配置重跑" -f $j, $a)
            }
        } else {
            Log "$j 第 1 次尝试：从头启动"
        }

        $jl = Join-Path $jobDir ("logs\queue_{0}_attempt{1}.log" -f (Get-Date -Format 'yyyy-MM-ddTHH-mm-ss'), $a)
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $runScript *> $jl
        $code = $LASTEXITCODE

        $ok = Test-Path -LiteralPath $finalModel
        $made = @(Get-ChildItem -LiteralPath $outDir -Filter '*.safetensors' -ErrorAction SilentlyContinue)
        Log ("{0} 第 {1} 次结束 exit={2} 最终模型={3} 产出 {4} 个 safetensors" -f $j, $a, $code, $ok, $made.Count)

        if ($ok) { break }
        if ($a -lt $maxAttempts) {
            $gone = Wait-JobPythonGone $j
            Log ("{0} 未跑完，残留进程已清={1}，20s 后重试" -f $j, $gone)
            Start-Sleep -Seconds 20
        }
    }

    if (-not (Test-Path -LiteralPath $finalModel)) {
        Log "$j 三次尝试均未产出最终模型，跳过继续后面的任务"
    }
}

"完成于 $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Set-Content -LiteralPath $doneFlag -Encoding utf8
Log '==== 五个任务全部跑完 ===='
