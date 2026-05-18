# Architecture

> Status: Day 1 scaffold. Populated as components land.

## Map

```
[host site] --script--> [widget bundle]
                              |
                              v
                       [FastAPI api] ---> [model_server]
                          |       \
                          |        +--> [LLM provider]
                          |
                  +-------+-------+-------+
                  v       v       v       v
              postgres  redis   minio   vault
                              \
                               +--> phoenix (OTel)
```

## Data flow (chat)

1. Widget posts to `/chat`.
2. Router validates JWT, delegates to `chat_service`.
3. Service: load memory → RAG retrieval → LLM tool loop → persist turn.
4. Every step emits an OTel span tagged with `user_id_hash`, `chat_id`, `tool`.
