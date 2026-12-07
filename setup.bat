@echo off
REM One-time setup for ClaimCheck on Windows. Double-click this file.
cd /d "%~dp0"
if not exist .venv (
  echo Creating Python environment...
  python -m venv .venv
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
echo.
echo Running tests...
pytest
echo.
echo Generating 50 synthetic bills...
python scripts\generate_bills.py --n 50
if not exist .env (
  copy .env.example .env >nul
  echo Created .env - open it and paste your GROQ_API_KEY.
)
echo.
echo Setup finished.
pause
