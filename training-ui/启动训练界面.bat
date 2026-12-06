@echo off
set "PATH=%~dp0..\node;%PATH%"
cd /d "%~dp0"
title Anima LoRA 训练界面
echo Anima LoRA 训练界面
echo.
echo   浏览器打开:  http://localhost:3000
echo   关闭这个窗口即停止服务
echo.
node server.js
pause
