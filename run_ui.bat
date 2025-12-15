@echo off
cd /d "%~dp0"
echo Starting Image Webnet UI...
streamlit run ui/app.py
pause