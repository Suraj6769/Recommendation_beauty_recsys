@echo off
REM Setup virtualenv, install dependencies, build artifacts (Windows cmd)
cd /d %~dp0
python --version
IF NOT EXIST .venv (
  python -m venv .venv
) ELSE (
  echo .venv already exists, skipping creation.
)
.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\build_artifacts.py --source synthetic
echo To start the server in this shell run:
dot .venv\Scripts\activate
npx uvicorn src.api.main:app --port 8000
pause
