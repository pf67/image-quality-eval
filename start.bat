@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 启动多模态图像生成质量自动化评测平台 (http://127.0.0.1:8780) ...
python eval_web_server.py --host 0.0.0.0 --port 8780
pause
