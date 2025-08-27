@echo off
REM ==================================================================
REM +++++++++++++Run Qwen Image Edit++++++++++++
REM Project helper link (ChatGPT conversation):
REM https://chatgpt.com/share/68ae0c29-c5f8-8011-97dd-18ab3e7f0280
REM ==================================================================
echo.
color 5F
echo +++++++++++++++++++++++++++++++++++++++++++
echo +++++++++++++Run Qwen Image Edit++++++++++++
echo +++++++++++++++++++++++++++++++++++++++++++
echo Link: https://chatgpt.com/share/68ae0c29-c5f8-8011-97dd-18ab3e7f0280
echo.
setlocal ENABLEDELAYEDEXPANSION
title Qwen PyQt — DEBUG (logs + pause)
set HF_HOME=D:\AI\hf_cache
set HUGGINGFACE_HUB_CACHE=%HF_HOME%\hub
set DIFFUSERS_CACHE=%HF_HOME%\diffusers
set TORCH_HOME=D:\AI\torch_cache

if not exist "%HF_HOME%" mkdir "%HF_HOME%"
if not exist "%HUGGINGFACE_HUB_CACHE%" mkdir "%HUGGINGFACE_HUB_CACHE%"
if not exist "%DIFFUSERS_CACHE%" mkdir "%DIFFUSERS_CACHE%"
if not exist "%TORCH_HOME%" mkdir "%TORCH_HOME%"

set XFORMERS_DISABLED=1
set DISABLE_XFORMERS=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:64
set PYTHONUNBUFFERED=1
set PYTHONFAULTHANDLER=1
set QT_DEBUG_PLUGINS=1
set QT_PLUGIN_PATH=

if not exist ".venv" ( python -m venv .venv )
call .venv\Scripts\activate

pip uninstall -y xformers
python -m pip install --upgrade pip
pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install --upgrade -r requirements.txt

if not exist logs mkdir logs
for /f "tokens=1-4 delims=/ " %%a in ("%date%") do (set dt=%%d%%b%%c)
for /f "tokens=1-3 delims=:." %%i in ("%time%") do (set tm=%%i%%j%%k)
set ts=%dt%_%tm%
set LOG=logs\run_%ts%.log

python -u main.py >> "%LOG%" 2>&1
echo ExitCode=%ERRORLEVEL% >> "%LOG%"
echo Logs saved to "%LOG%"
pause
