@echo off
rem Lance Ollama, l API FastAPI et l interface Streamlit de NeuroLex RAG
cd /d "%~dp0"
set "OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if not exist "%OLLAMA%" set "OLLAMA=ollama"
start "Ollama" cmd /k ""%OLLAMA%" serve"
timeout /t 3 /nobreak >nul
start "API NeuroLex" cmd /k "call .venv\Scripts\activate.bat && uvicorn api:app --app-dir src"
timeout /t 12 /nobreak >nul
start "Interface NeuroLex" cmd /k "call .venv\Scripts\activate.bat && streamlit run src\app.py"
