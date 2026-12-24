#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXTERNAL_DIR="$PROJECT_ROOT/external"
mkdir -p "$EXTERNAL_DIR"

if ! grep -qxF 'external/*' "$PROJECT_ROOT/.gitignore"; then
  echo "WARNING: .gitignore is missing the 'external/*' ignore rule." >&2
fi

UPDATE=false
if [[ "${1:-}" == "--update" ]]; then
  UPDATE=true
fi

declare -a REPOS=(
  "browser-use|https://github.com/browser-use/browser-use.git"
  "open-interpreter|https://github.com/OpenInterpreter/open-interpreter.git"
  "OmniParser|https://github.com/microsoft/OmniParser.git"
  "UI-TARS-desktop|https://github.com/bytedance/UI-TARS-desktop.git"
  "garak|https://github.com/NVIDIA/garak.git"
  "promptfoo|https://github.com/promptfoo/promptfoo.git"
  "gitleaks|https://github.com/gitleaks/gitleaks.git"
  "litellm|https://github.com/BerriAI/litellm.git"
  "one-api|https://github.com/songquanpeng/one-api.git"
)

for entry in "${REPOS[@]}"; do
  name="${entry%%|*}"
  repo="${entry#*|}"
  destination="$EXTERNAL_DIR/$name"
  if [[ -d "$destination/.git" ]]; then
    if [[ "$UPDATE" == true ]]; then
      echo "Updating $name"
      git -C "$destination" pull --ff-only
    else
      echo "Skipping $name (already cloned)"
    fi
  else
    if [[ -e "$destination" ]]; then
      echo "Refusing unsafe destination: $destination" >&2
      exit 1
    fi
    echo "Cloning $name"
    git clone --depth 1 "$repo" "$destination"
  fi
done

printf '\nTool availability:\n'
print_status() {
  local tool="$1"
  local link="$2"
  if command -v "$tool" >/dev/null 2>&1; then
    printf '%-12s FOUND       %s\n' "$tool" "$link"
  else
    printf '%-12s MISSING     %s\n' "$tool" "$link"
  fi
}
print_status docker "https://docs.docker.com/get-docker/"
print_status ollama "https://ollama.com/download"
print_status node "https://nodejs.org/"
print_status git "https://git-scm.com/downloads"
print_status python "https://www.python.org/downloads/"

printf '\nLocal port status:\n'
for port in 8000 11434 4000 6333 3000 9090 3310; do
  if (echo >/dev/tcp/127.0.0.1/"$port") >/dev/null 2>&1; then
    printf '127.0.0.1:%-5s LIVE\n' "$port"
  else
    printf '127.0.0.1:%-5s OFFLINE\n' "$port"
  fi
done
