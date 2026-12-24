<div align="center">
  <img src="assets/sekhemos-logo.svg" alt="SekhemOS gold Egyptian-inspired AI emblem" width="420">
  <h1>SekhemOS</h1>
  <p><strong>Your AI-powered enterprise assistant, ready on your phone.</strong></p>
  <p>Created by <strong>Eng. Saad Refaat</strong></p>
</div>

SekhemOS is an Android AI assistant with two ways to work:

- **Direct Mobile:** Use Groq, Gemini, or OpenRouter from your phone. No laptop or local server required. Create plans, outreach drafts, and downloadable reports.
- **Gateway:** Optionally connect a SekhemOS Gateway for live web research, approvals, and the full agent and tool stack.

Direct Mobile creates AI-generated drafts; it does not browse the web or verify live listings.

## Install on Android

1. [Download the SekhemOS APK](https://github.com/engsaad189-byte/SekhemOS/releases/download/v1.0.3/app-debug.apk).
2. Open the downloaded APK and approve Android's install prompt. If asked, allow your browser or file manager to install apps.
3. Open SekhemOS and tap **Quick Start (Direct API Key)**.
4. Choose a provider, paste your API key, then tap **Use Direct Mode**.
5. Enter a location and goal, then tap **Launch Mission**.

Your key stays in memory unless you explicitly check **Save this API key on this device**. You can copy the report or download it as Markdown or CSV.

## Optional: Connect a Gateway

Tap the status pill in the top-right corner, choose **Gateway**, enter your Gateway URL, and tap **Connect Gateway**. If it is unavailable, the app falls back to Direct Mobile Mode.

## Run the Gateway on a computer

Requires Python 3.11 or newer.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python launcher.py
```

The local dashboard opens at `http://127.0.0.1:8000/dashboard`. For mobile Gateway access, the phone and computer must be able to reach the Gateway address.

## Security basics

- Never put provider keys in source code or commit them to Git.
- API keys are not saved on-device unless you opt in; Gateway session tokens remain memory-only.
- Direct Mobile does not claim that generated content is verified research.
- The mobile client has no external CDN and uses safe DOM text rendering.

## Build from source

```bash
# Android APK (requires Node.js 20+ and Android SDK)
bash scripts/build_apk.sh

# Linux executable
bash scripts/build_linux.sh

# Run tests
python -m pytest -q
```

Windows executable build: run `scripts\build_windows.bat` from Command Prompt.
