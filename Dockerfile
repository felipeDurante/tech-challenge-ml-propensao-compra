FROM python:3.12-slim AS builder

ENV POETRY_VERSION=2.5.2 \
    POETRY_HOME=/opt/poetry \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/poetry/bin:/opt/venv/bin:$PATH" \
    POETRY_VIRTUALENVS_CREATE=false \
    POETRY_NO_INTERACTION=1

RUN python -m venv "$POETRY_HOME" \
    && "$POETRY_HOME/bin/pip" install --no-cache-dir "poetry==$POETRY_VERSION" \
    && python -m venv "$VIRTUAL_ENV"

WORKDIR /app

COPY pyproject.toml poe try.lock README.md ./
COPY src ./src

RUN poetry install --only main --no-ansi

FROM python:3.12-slim

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    HOME=/tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app \
    && useradd --system --gid app --no-create-home --home-dir /nonexistent app

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/src /app/src

RUN mkdir -p /app/models && chown root:root /app/models && chmod 755 /app/models

USER app:app

EXPOSE 8000

CMD ["uvicorn", "propensao_compra.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
