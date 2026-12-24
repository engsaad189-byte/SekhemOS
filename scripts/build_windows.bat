@echo off
setlocal
cd /d "%~dp0.."

where py >nul 2>&1
if errorlevel 1 (
  echo Python is required. Install Python 3.11+ from https://www.python.org/downloads/windows/
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv
  if errorlevel 1 py -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pyinstaller

pyinstaller --clean --noconfirm build_exe.spec
if errorlevel 1 exit /b %errorlevel%

if exist "dist\AIEnterpriseFirewall.exe" (
  echo Built dist\AgentSecurityFirewall.exe
  copy /y "dist\AIEnterpriseFirewall.exe" "dist\AgentSecurityFirewall.exe" >nul
) else if exist "dist\AIEnterpriseFirewall\AIEnterpriseFirewall.exe" (
  echo Built dist\AIEnterpriseFirewall\AIEnterpriseFirewall.exe
  mkdir dist 2>nul
  copy /y "dist\AIEnterpriseFirewall\AIEnterpriseFirewall.exe" "dist\AgentSecurityFirewall.exe" >nul
) else (
  echo Build output was not found.
  exit /b 1
)

echo Run: dist\AgentSecurityFirewall.exe
