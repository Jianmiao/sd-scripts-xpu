@echo off
set "PATH=%~dp0node;%PATH%"
cd /d "%~dp0training-ui"
title Anima LoRA 训练 WebUI
where node >nul 2>nul
if errorlevel 1 (
    echo [!] 没有找到 node，请确认 Node.js 已安装并在 PATH 里。
    echo.
    pause
    exit /b 1
)
echo =============================================
echo  Anima LoRA 训练 WebUI
echo  服务就绪后浏览器会自动打开 http://localhost:3000
echo  关闭本窗口即停止服务
echo =============================================
echo.
start /min cmd /c "%~dp0training-ui\open_when_ready.bat"
node server.js
echo.
echo WebUI 已退出。
pause
