"""Runtime configuration, all overridable by environment variables."""

import os

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
# "transformers" (works on CPU and GPU) or "vllm" (GPU hosts only).
BACKEND = os.environ.get("BACKEND", "transformers")
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))
# Generation defaults for the /generate endpoint.
DEFAULT_MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "64"))
DEFAULT_TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.0"))
# Where Hugging Face caches downloaded weights.
HF_HOME = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
