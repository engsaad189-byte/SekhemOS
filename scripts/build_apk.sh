#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MOBILE_ROOT="$PROJECT_ROOT/mobile"

cd "$MOBILE_ROOT"

if ! command -v node >/dev/null 2>&1; then
  echo "Node.js 20+ is required: https://nodejs.org/" >&2
  exit 1
fi
if ! command -v npm >/dev/null 2>&1; then
  echo "npm is required: https://docs.npmjs.com/downloading-and-installing-node-js" >&2
  exit 1
fi
if [[ -z "${ANDROID_HOME:-}" && -z "${ANDROID_SDK_ROOT:-}" ]]; then
  echo "ANDROID_HOME or ANDROID_SDK_ROOT must point to the Android SDK." >&2
  exit 1
fi
if ! command -v java >/dev/null 2>&1; then
  echo "Java 17 is required: https://adoptium.net/" >&2
  exit 1
fi

npm install
if [[ ! -d "$MOBILE_ROOT/android" ]]; then
  npx cap add android
fi
npx cap sync android

cd "$MOBILE_ROOT/android"
chmod +x gradlew
./gradlew assembleDebug

APK="$MOBILE_ROOT/android/app/build/outputs/apk/debug/app-debug.apk"
if [[ ! -f "$APK" ]]; then
  echo "Android APK was not produced." >&2
  exit 1
fi
echo "Built: $APK"
