# 双卡动态调度队列 v2（2026-11-29）
# 原则：哪张卡闲着，下一个待跑任务就上哪张卡。
#   * 任务优先级顺序：蝎子精 -> 墨中梦 -> 月狐娘V2 -> 空调 -> 冷澈 -> 凛羽枭；
#   * 每次启动前把该任务 config.toml 的 gpu_ids 改写为空闲卡编号，再经 UI API 启动；
#   * UI 每次 start 都从磁盘重读 config（生成 ZE_AFFINITY_MASK 绑卡），故改配置即时生效；
#   * 日志尾部出现「训练完成」-> completed；running=false 且未完成 -> 重试（每任务最多 6 次，超了 blocked 跳过，冷却 180 秒防止立即重撞）；
#   * UI 掉线 -> 自动 Start-ScheduledTask LoraTrainingUI，UI 恢复前绝不启动新任务；
#   * 状态 chain_state.json（version=2: tasks[{name,status,card,retries,cooldown}]），日志 chain.log；
#   * 存在 chain_stop.flag -> 立即退出，不再启动任何任务。
$ErrorActionPreference = 'SilentlyContinue'
$ROOT   = 'C:\lora训练炉'
$UIJOB  = 'C:\lora训练炉\training-ui\jobs'
$API    = 'http://127.0.0.1:3000/api/jobs'
$LOG    = 'C:\lora训练炉\.collab\tmp\chain.log'
$STATE  = 'C:\lora训练炉\.collab\tmp\chain_state.json'
$STOPF  = 'C:\lora训练炉\.collab\tmp\chain_stop.flag'
$JOBS   = @('蝎子精','墨中梦','月狐娘V2','空调','冷澈','凛羽枭')
$CARDS  = @(0,1)

function W($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Add-Content -LiteralPath $LOG -Encoding UTF8 }
function Enc($s) { [uri]::EscapeDataString($s) }
function UiUp { try { return ((Invoke-WebRequest 'http://127.0.0.1:3000/' -TimeoutSec 6 -UseBasicParsing).StatusCode -eq 200) } catch { return $false } }
function Status($n) { try { return ((Invoke-RestMethod "$API/$(Enc $n)/train/status" -TimeoutSec 10).running) } catch { return $null } }
function StartJob($n) {
  try { $r = Invoke-RestMethod "$API/$(Enc $n)/train/start" -Method Post -Body '{}' -ContentType 'application/json' -TimeoutSec 60; W "$n start -> $($r | ConvertTo-Json -Compress)"; return $true }
  catch { W "$n start failed: $($_.Exception.Message)"; return $false }
}
function SaveState { $script:st.updated = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'); $script:st | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $STATE -Encoding UTF8 }
function SetGpuIds($n, $card) {
  $cfg = "$UIJOB\$n\config.toml"
  if (-not (Test-Path -LiteralPath $cfg)) { W "$n config.toml missing"; return $false }
  $txt = Get-Content -LiteralPath $cfg -Raw -Encoding UTF8
  if ($txt -match '(?m)^gpu_ids\s*=') { $txt = $txt -replace '(?m)^gpu_ids\s*=.*', "gpu_ids = `"$card`"" }
  else { $txt = "gpu_ids = `"$card`"`r`n" + $txt }
  [System.IO.File]::WriteAllText($cfg, $txt, (New-Object System.Text.UTF8Encoding($false)))
  W "$n gpu_ids -> $card"
  return $true
}
function TrainDone($n) {
  $lj = Get-ChildItem -LiteralPath "$UIJOB\$n\logs" -Filter 'train_*.log' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
  if ($lj) { $tail = Get-Content -LiteralPath $lj.FullName -Tail 8 -Encoding UTF8; if ($tail -match '训练完成') { return $true } }
  return $false
}

# ---- 状态初始化 / 迁移：探测各任务 UI 状态，把正在跑的收编 ----
$st = $null
if (Test-Path -LiteralPath $STATE) { try { $st = Get-Content -LiteralPath $STATE -Raw -Encoding UTF8 | ConvertFrom-Json } catch {} }
if (-not $st -or -not $st.version -or [int]$st.version -lt 2) {
  W 'init v2 state, probing UI for running jobs'
  $tasks = @()
  foreach ($j in $JOBS) {
    $r = Status $j
    if ($r -eq $true) {
      $cfg = Get-Content -LiteralPath "$UIJOB\$j\config.toml" -Raw -Encoding UTF8
      $card = 0; if ($cfg -match '(?m)^gpu_ids\s*=\s*"(\d+)"') { $card = [int]$Matches[1] }
      $tasks += [pscustomobject]@{ name=$j; status='running'; card=$card; retries=0; cooldown='' }
      W "$j adopted: running on card$card"
    } else {
      $tasks += [pscustomobject]@{ name=$j; status='pending'; card=-1; retries=0; cooldown='' }
    }
  }
  $st = [pscustomobject]@{ version=2; updated=''; tasks=$tasks }
  SaveState
} else {
  W "v2 state loaded, tasks=$($st.tasks.Count)"
}

W 'dispatcher v2 started (dual-card: idle card takes next pending job)'
$deadline = (Get-Date).AddHours(336)
while ((Get-Date) -lt $deadline) {
    if (Test-Path -LiteralPath $STOPF) { W 'stop flag found, dispatcher exit'; break }
    if (-not (UiUp)) {
        W 'ui down, try start LoraTrainingUI'
        Start-ScheduledTask -TaskName 'LoraTrainingUI' -ErrorAction SilentlyContinue
        Start-Sleep 60; continue
    }
    $now = Get-Date

    # 1) 对账：running 任务问 UI 是否还活着
    $changed = $false
    foreach ($t in $st.tasks) {
        if ($t.status -ne 'running') { continue }
        $r = Status $t.name
        if ($r -eq $true) { continue }
        if ($null -eq $r) { W "$($t.name) status query failed this round, keep waiting"; continue }
        if (TrainDone $t.name) {
            W "$($t.name) finished on card$($t.card)"
            $t.status = 'completed'; $t.card = -1; $changed = $true
        } else {
            $t.retries = [int]$t.retries + 1
            if ($t.retries -ge 6) { W "$($t.name) not running after $($t.retries) tries, mark blocked"; $t.status = 'blocked'; $t.card = -1 }
            else { W "$($t.name) crashed/not running, requeue attempt#$($t.retries)"; $t.status = 'pending'; $t.card = -1; $t.cooldown = $now.AddSeconds(180).ToString('o') }
            $changed = $true
        }
    }
    if ($changed) { SaveState }

    # 2) 派发：哪张卡闲着就取优先级最高的 pending 任务
    foreach ($card in $CARDS) {
        $busy = $false
        foreach ($t in $st.tasks) { if ($t.status -eq 'running' -and $t.card -eq $card) { $busy = $true; break } }
        if ($busy) { continue }
        $next = $null
        foreach ($t in $st.tasks) {
            if ($t.status -ne 'pending') { continue }
            if ($t.cooldown -and ([datetime]$t.cooldown) -gt $now) { continue }
            $next = $t; break
        }
        if (-not $next) { continue }
        if (-not (SetGpuIds $next.name $card)) { $next.status = 'blocked'; SaveState; continue }
        $ok = StartJob $next.name
        if ($ok) {
            Start-Sleep 20
            $r = Status $next.name
            if ($r -eq $true) { $next.status = 'running'; $next.card = $card; $next.cooldown = ''; W "$($next.name) confirmed running on card$card" }
            else { $next.retries = [int]$next.retries + 1; if ($next.retries -ge 6) { $next.status = 'blocked'; $next.card = -1 } else { $next.status = 'pending'; $next.cooldown = (Get-Date).AddSeconds(180).ToString('o') }; W "$($next.name) start not confirmed (running=$r)" }
        } else {
            $next.retries = [int]$next.retries + 1
            if ($next.retries -ge 6) { $next.status = 'blocked'; $next.card = -1 } else { $next.status = 'pending'; $next.cooldown = (Get-Date).AddSeconds(180).ToString('o') }
        }
        SaveState
        Start-Sleep 5
    }

    $left = @($st.tasks | Where-Object { $_.status -notin @('completed','blocked') })
    if ($left.Count -eq 0) { W 'all jobs completed/blocked, dispatcher exit'; break }
    Start-Sleep 120
}
W 'dispatcher loop ended'
