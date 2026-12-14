#!/usr/bin/env bash
# Uso: MOTOR_MODEL=Qwen/Qwen2.5-1.5B-Instruct ./run.sh   (puerto: PORT, por defecto 8765)
cd "$(dirname "$0")"
exec .venv/bin/uvicorn motor.server:app --host 127.0.0.1 --port "${PORT:-8765}"
