@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在啟動單車租借營收分析與預測平台 (Streamlit)...
streamlit run bike_rental_app.py
pause
