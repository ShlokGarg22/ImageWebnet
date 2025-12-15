@echo off
cd /d "%~dp0"
echo Starting Image Webnet Backend...
uvicorn api.server:app --reload --port 8000
pause