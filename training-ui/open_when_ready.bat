@echo off
rem poll localhost:3000 until ready, then open browser once
for /l %%i in (1,1,120) do (
  curl -s -o nul -m 1 http://localhost:3000 && (
    start "" http://localhost:3000
    exit /b 0
  )
  ping -n 2 127.0.0.1 >nul
)
