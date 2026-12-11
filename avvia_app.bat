@echo off
cd /d "%~dp0"
echo Avvio Web App Previsione Piene Fiume Senio...
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501
pause
