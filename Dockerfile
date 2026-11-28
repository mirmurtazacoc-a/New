FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN groupadd -r -g 10001 trader && useradd -r -u 10001 -g trader -d /app trader

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir aiohttp==3.11.16 python-dotenv==1.0.1 ccxt==4.5.94 pydantic==2.11.3 numpy==2.2.4

COPY trading_agent /app/trading_agent
COPY PROGRESS.md /app/PROGRESS.md
COPY docs /app/docs

RUN mkdir -p /app/data/agent/policies && chown -R 10001:10001 /app

USER 10001:10001

EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=6s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request, sys; r = urllib.request.urlopen('http://127.0.0.1:8090/healthz', timeout=4); sys.exit(0 if r.status == 200 else 1)"

# Reads AGENT_MODE, PAPER_BALANCE_USD, AGENT_TIMEFRAME, AGENT_POLL_SECONDS, AGENT_HEALTH_PORT from env
CMD ["python", "-m", "trading_agent.runtime"]
