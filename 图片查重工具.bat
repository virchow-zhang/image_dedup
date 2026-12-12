@echo off
setlocal
chcp 65001 >nul
title 科研图片查重 v6
set "TARGET=%~dp0."
if not "%~1"=="" set "TARGET=%~f1"
if not exist "%TARGET%\." goto :fail
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if errorlevel 1 (
    echo 请先安装 Python 3.10 或更新版本，并添加到 PATH。
    goto :fail
)
python -c "import cv2,numpy,PIL; assert hasattr(cv2,'SIFT_create')" >nul 2>&1
if errorlevel 1 (
    echo 正在安装依赖...
    python -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 goto :fail
)
python "%~dp0image_dedup.py" "%TARGET%" --report "%TARGET%\report.html" --json "%TARGET%\report.json" --strict
if errorlevel 3 goto :fail
if errorlevel 2 goto :partial
if errorlevel 1 goto :fail
start "" "%TARGET%\report.html"
pause
exit /b 0
:partial
echo 检查不完整，请查看警告并确认本次报告的时间。
pause
exit /b 2
:fail
echo 未能完成检查。请核对以上提示及图片目录。
pause
exit /b 1
