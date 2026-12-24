# SekhemOS

**Creator: Eng. Saad Refaat (م. سعد رفعت)**

## وصف الأداة

**SekhemOS** منصة تشغيل ومساعدة ذكية للشركات، تجمع بين تطبيق Android مستقل يعمل مباشرةً مع مزوّدي الذكاء الاصطناعي، وبوابة اختيارية على الكمبيوتر للوصول إلى البحث المباشر وسير عمل الوكلاء والأدوات. تساعدك على تخطيط المهام، إعداد مسودات التواصل والتقارير، ومراجعة الموافقات، مع ضوابط لحماية البيانات وعزل العمليات. الوضع المباشر لا يحتاج كمبيوتر أو خادمًا محليًا، ولا يدّعي التحقق من معلومات أو عروض حية؛ استخدم البوابة الاختيارية عند الحاجة إلى البحث عبر الويب أو قدرات النظام الكاملة.

## Tool Description

**SekhemOS** is an AI-powered enterprise assistant platform with a standalone Android app and an optional computer-hosted Gateway. The mobile app can connect directly to Groq, Google Gemini, or OpenRouter to brainstorm, plan missions, draft outreach, and create structured reports without a laptop or local server. Gateway Mode optionally adds live web research, approval workflows, and the broader agent and tool stack. Security controls include memory-only credentials by default, explicit opt-in for saving a provider key on the device, and a zero-trust Gateway architecture. Direct Mode generates AI drafts; it does not browse the web or verify live listings.

## Fastest Start: Android APK

Download the current standalone Android client:

**https://github.com/engsaad189-byte/SekhemOS/releases/download/v1.0.3/app-debug.apk**

On Android:

1. Install `app-debug.apk`.
2. Open SekhemOS.
3. Tap **Quick Start (Direct API Key)**.
4. Choose Groq, Google Gemini, or OpenRouter.
5. Paste the provider key.
6. Leave **Save this API key on this device** unchecked for memory-only use, or enable it explicitly.
7. Tap **Use Direct Mode**, enter a mission, and launch it.

Direct Mobile Mode does not browse the web or claim to verify live listings. It creates planning drafts, lead-segment drafts, outreach drafts, structured summaries, and downloadable reports. Connect Gateway Mode only when live browser research and the full agent fleet are required.

## Direct Provider Settings

Direct API calls use HTTPS provider endpoints:

| Provider | Key stored | Default behavior |
|---|---|---|
| Groq | In memory by default | Optional explicit device save |
| Google Gemini | In memory by default | Optional explicit device save |
| OpenRouter | In memory by default | Optional explicit device save |

The provider key is never written to source code or the repository. An explicitly saved key uses browser device storage; otherwise it remains in memory for the app session.

## Optional Laptop Gateway

Gateway Mode is useful for live mission research, Chrome/browser tools, Docker services, 60-agent workflows, approvals, and the full desktop stack.

1. Open the top-right status pill.
2. Select **Gateway**.
3. Enter the HTTPS or reachable LAN gateway URL.
4. Optionally enter a verified memory-only JWT session token.
5. Tap **Connect Gateway**.

If the saved Gateway cannot be reached, SekhemOS stays usable and returns to Direct Mobile Mode.

## Desktop and API

```bash
python launcher.py
```

The desktop gateway normally exposes:

- Dashboard: `http://127.0.0.1:8000/dashboard`
- Health: `http://127.0.0.1:8000/health`
- Metrics: `http://127.0.0.1:8000/metrics`

Environment variables can be defined in `.env`, but never commit real credentials.

## Docker

```bash
docker compose up -d
docker compose ps
```

The firewall is host-bound to `127.0.0.1:8000`; standalone services remain on the internal Docker network.

## Build Windows

```bat
scripts\build_windows.bat
```

Output:

```text
dist\AgentSecurityFirewall.exe
```

## Build Linux

```bash
bash scripts/build_linux.sh
```

Output:

```text
dist/AgentSecurityFirewall
```

## Build Android

```bash
bash scripts/build_apk.sh
```

Output:

```text
mobile/android/app/build/outputs/apk/debug/app-debug.apk
```

## Tests

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
bash -n scripts/pull_tools.sh scripts/build_linux.sh scripts/build_apk.sh
```

## Security Model

- API keys are never hardcoded.
- Direct API keys are memory-only unless device saving is explicitly selected.
- JWT session tokens are memory-only.
- The mobile client uses DOM text nodes and `createElement`; it does not use `innerHTML`.
- The mobile client has no external CDN dependency.
- Gateway URLs are validated and background probes fail over to Direct Mode.
- Direct reports are clearly marked as AI drafts rather than live-verified research.

## Creator Attribution

Created by **Eng. Saad Refaat** — **م. سعد رفعت**
