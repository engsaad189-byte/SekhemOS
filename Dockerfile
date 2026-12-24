FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --create-home --shell /usr/sbin/nologin appuser

COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip && python -m pip install -r /app/requirements.txt

COPY --chown=appuser:appgroup core /app/core
COPY --chown=appuser:appgroup config /app/config
COPY --chown=appuser:appgroup static /app/static
COPY --chown=appuser:appgroup launcher.py /app/launcher.py

RUN mkdir -p /app/reports && chown appuser:appgroup /app/reports

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl --fail --silent --show-error http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "core.proxy:app", "--host", "0.0.0.0", "--port", "8000"]
