# The promptkeep hub: the server that stores Claude Code sessions.
# How to run it: docs/hub/DEPLOY.md
FROM python:3.13-slim

# Only what the package is built from; .dockerignore keeps the rest out.
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[hub]"

# Not root, and /data belongs to the hub before it becomes a volume: a new named
# volume copies its owner from here.
RUN useradd --system --user-group --uid 10001 --home-dir /data --shell /usr/sbin/nologin hub \
    && install -d -o hub -g hub -m 700 /data
VOLUME /data
WORKDIR /data
USER hub

ENV PROMPTKEEP_HUB_DATA=/data PYTHONUNBUFFERED=1
EXPOSE 8421

# Every endpoint wants a token, so a healthy hub is one that answers 401 without one.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s CMD ["python", "-c", \
    "import http.client as h; c = h.HTTPConnection('127.0.0.1', 8421, timeout=4); c.request('GET', '/v1/whoami'); raise SystemExit(c.getresponse().status != 401)"]

CMD ["promptkeep", "hub", "serve", "--host", "0.0.0.0"]
