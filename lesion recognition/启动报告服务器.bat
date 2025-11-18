@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo    辣椒病害检测系统 - 训练结果报告服务器
echo ============================================================
echo.
echo 正在启动本地服务器...
echo 端口: 8888
echo.
echo 提示: 按 Ctrl+C 可停止服务器
echo ============================================================
echo.

timeout /t 2 /nobreak >nul
start http://localhost:8888/训练结果报告.html

python -m http.server 8888

