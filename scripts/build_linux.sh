#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3.11+ is required. Install from https://www.python.org/downloads/" >&2
  exit 1
fi

if [[ ! -x ".venv/bin/python" ]]; then
  python3 -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
if ! .venv/bin/python -m PyInstaller --version >/dev/null 2>&1; then
  .venv/bin/python -m pip install pyinstaller
fi

.venv/bin/python -m PyInstaller --clean --noconfirm build_exe.spec

if [[ -f "dist/AIEnterpriseFirewall" ]]; then
  mv -f "dist/AIEnterpriseFirewall" "dist/AgentSecurityFirewall"
elif [[ -f "dist/AIEnterpriseFirewall/AIEnterpriseFirewall" ]]; then
  cp "dist/AIEnterpriseFirewall/AIEnterpriseFirewall" "dist/AgentSecurityFirewall"
else
  echo "Linux build output was not found." >&2
  exit 1
fi

chmod 0755 "dist/AgentSecurityFirewall"
echo "Built: dist/AgentSecurityFirewall"
echo "Run: ./dist/AgentSecurityFirewall"
