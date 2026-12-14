# Motor de inferencia (PyTorch + OpenCode)

Carga modelos de Hugging Face con PyTorch (CUDA / MPS / CPU, autodetectado) y los sirve con una API compatible con OpenAI, para usarlos desde [OpenCode](https://opencode.ai).

## Uso
```bash
./run.sh                                   # arranca en 127.0.0.1:8765 con Qwen2.5-0.5B-Instruct
MOTOR_MODEL=Qwen/Qwen2.5-1.5B-Instruct ./run.sh
opencode                                   # en este directorio: lee opencode.json
```

## Endpoints
- `GET /health`, `GET /v1/models`
- `POST /v1/chat/completions` (con `stream: true` para SSE)
- `POST /v1/models/load` `{"model": "org/nombre"}` · `DELETE /v1/models/{org/nombre}`

Los modelos no cargados se descargan y cargan en la primera petición. Para añadir uno a OpenCode, ponlo en `models` de `opencode.json`.

## Tests
`.venv/bin/pytest -q tests`

## Límites
Sin tool-calling: los modelos pequeños no lo soportan fiable, así que OpenCode funciona como chat, no como agente que edita ficheros. Para eso hace falta un modelo grande con soporte de herramientas.
