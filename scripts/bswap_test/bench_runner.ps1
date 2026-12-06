$ErrorActionPreference='Continue'
$root='C:\lora训练炉'; $td=Join-Path $root '.collab\tmp\bswap_test'
$summary=Join-Path $td 'bench_summary.txt'
function W($s){ Add-Content -LiteralPath $summary -Value ("{0}  {1}" -f (Get-Date -Format 'HH:mm:ss'),$s) -Encoding utf8 }
$base=Get-Content -LiteralPath (Join-Path $td 'test_config.toml') -Raw -Encoding UTF8
$variants=@(
 @{n='base';    mode='';       unsloth=$false; cap=22},
 @{n='unsloth'; mode='';       unsloth=$true;  cap=22},
 @{n='lowmem';  mode='lowmem'; unsloth=$false; cap=32}
)
W "==== 测试开始（修正版）===="
foreach($v in $variants){
  $cfg = $base -replace 'output_name\s*=\s*"[^"]*"', ('output_name = "bench_' + $v.n + '"')
  $cfg = $cfg -replace 'blocks_to_swap\s*=\s*\d+','blocks_to_swap = 0'
  $cfgPath=Join-Path $td ("cfg_"+$v.n+".toml")
  [IO.File]::WriteAllText($cfgPath,$cfg,(New-Object System.Text.UTF8Encoding($false)))
  $logPath=Join-Path $td ("log_"+$v.n+".log")
  $launch=Join-Path $td ("run_"+$v.n+".ps1")
  $head = "`$env:ZE_AFFINITY_MASK='0'`r`n`$env:PYTHONUTF8='1'`r`n`$env:PYTHONIOENCODING='utf-8'`r`n`$env:ANIMA_XPU_ATTN_GC='1'`r`n`$env:OMP_NUM_THREADS='8'`r`n"
  if($v.mode){ $head += "`$env:ANIMA_XPU_ATTN_MODE='$($v.mode)'`r`n" }
  $cli = if($v.unsloth){' --unsloth_offload_checkpointing'} else {''}
  $body = $head + "Set-Location '$root'`r`n& '$root\venv\Scripts\python.exe' -u anima_train_network.py --config_file '$cfgPath'$cli *> '$logPath'`r`n"
  [IO.File]::WriteAllText($launch,$body,(New-Object System.Text.UTF8Encoding($true)))
  if(Test-Path -LiteralPath $logPath){ Remove-Item -LiteralPath $logPath -Force }
  W "=== $($v.n) 启动 (cap $($v.cap) min) ==="
  $p=Start-Process powershell.exe -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',$launch -WindowStyle Hidden -PassThru
  $maxD=0;$maxS=0;$maxStep=0;$t0=Get-Date;$samples=@()
  while(((Get-Date)-$t0).TotalMinutes -lt $v.cap){
    Start-Sleep -Seconds 15
    $txt = Get-Content -LiteralPath $logPath -Raw -Encoding Default -ErrorAction SilentlyContinue
    if($txt){
      $m=[regex]::Matches($txt,'(\d+)/236 \[[^\]]*?s/it')
      if($m.Count){ $maxStep=[int]$m[$m.Count-1].Groups[1].Value }
    }
    $procs=@(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like ("*cfg_"+$v.n+".toml*") })
    if($procs.Count -eq 0 -and (((Get-Date)-$t0).TotalSeconds -gt 240) -and $maxStep -eq 0){ break }
    if($procs.Count -gt 0){
      $pidBig=($procs | Sort-Object WorkingSetSize -Descending | Select-Object -First 1).ProcessId
      $cs=(Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -EA SilentlyContinue).CounterSamples | Where-Object { $_.InstanceName -like ("pid_"+$pidBig+"_*") }
      $ss=(Get-Counter '\GPU Process Memory(*)\Shared Usage' -EA SilentlyContinue).CounterSamples | Where-Object { $_.InstanceName -like ("pid_"+$pidBig+"_*") }
      if($cs){ $d=($cs | Measure-Object CookedValue -Sum).Sum/1MB; if($d -gt $maxD){$maxD=$d} }
      if($ss){ $s=($ss | Measure-Object CookedValue -Sum).Sum/1MB; if($s -gt $maxS){$maxS=$s} }
    }
    if($maxStep -ge 6){ break }
  }
  $endStep=$maxStep
  foreach($pp in @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like ("*cfg_"+$v.n+".toml*") })){ Stop-Process -Id $pp.ProcessId -Force -EA SilentlyContinue }
  if($p){ Stop-Process -Id $p.Id -Force -EA SilentlyContinue }
  Start-Sleep -Seconds 8
  W ("RESULT {0}: 跑到{1}步 峰值Dedicated={2:N0}MB 峰值Shared={3:N0}MB 用时{4:N1}分" -f $v.n,$endStep,$maxD,$maxS,(((Get-Date)-$t0).TotalMinutes))
}
W "==== 全部测试结束 ===="