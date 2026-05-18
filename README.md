# Maintainer's Copilot

Authenticated chatbot for open-source maintainers. Single LLM with tool
calling, advanced RAG over project corpora, a fine-tuned classifier, NER,
and long-term memory.

## Layout

| Path           | What lives here |
|----------------|-----------------|
| `app/`         | FastAPI modular monolith (api → services → repositories) |
| `chatbot/`     | Streamlit admin & chat UI |
| `widget/`      | Embeddable React widget |
| `host_app/`    | Demo host page for the widget |
| `model_server/`| FastAPI server for classifier / NER / summarizer |
| `data_ml/`     | Data extraction scripts, notebooks, golden sets |
| `docs/`        | ARCH, DECISIONS, RUNBOOK, EVALS, SECURITY |
| `tests/`       | Pytest suite (includes mandatory redaction test) |

## Quick start

```bash
cp .env.example .env
docker compose up --build
open http://localhost:8000/docs
```

## Gradesheet checklist

- [ ] Modular monolith boundaries enforced — see [docs/ARCH.md](docs/ARCH.md)
- [ ] Decisions defended — see [docs/DECISIONS.md](docs/DECISIONS.md)
- [ ] Local bring-up reproducible — see [docs/RUNBOOK.md](docs/RUNBOOK.md)
- [ ] Eval methodology documented — see [docs/EVALS.md](docs/EVALS.md)
- [ ] Vault + redaction + auth — see [docs/SECURITY.md](docs/SECURITY.md)
- [ ] CI fails on eval regression — see `.github/workflows/eval_ci.yml`
