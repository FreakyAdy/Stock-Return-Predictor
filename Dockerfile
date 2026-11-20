FROM node:24-alpine AS frontend
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.11-slim AS research
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.11.16 /uv /uvx /bin/
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
RUN uv sync --frozen --no-dev
COPY configs/ ./configs/
COPY docs/ ./docs/
COPY --from=frontend /app/web/dist ./web/dist
RUN mkdir -p runs data/cache
ENTRYPOINT ["uv", "run", "srp"]
CMD ["run", "--config", "configs/default.yaml"]
