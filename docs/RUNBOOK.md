# Runbook

## Local bring-up

```bash
cp .env.example .env
docker compose up --build
```

URLs:
- API: http://localhost:8000/docs
- MinIO console: http://localhost:9001  (minioadmin / minioadmin)
- Vault: http://localhost:8200 (token: `dev-root-token`)
- Phoenix: http://localhost:6006

## Migrations

```bash
docker compose exec api alembic upgrade head
```

## Smoke test

```bash
curl http://localhost:8000/health
```
