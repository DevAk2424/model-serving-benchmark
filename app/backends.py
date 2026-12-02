"""Model backends behind one small interface.

Two backends share the same ``generate()`` contract so the API and the
benchmark never care which engine is running:

* ``TransformersBackend`` — Hugging Face Transformers. Works on CPU and GPU.
  This is what actually runs in this sandbox (no GPU here).
* ``VllmBackend`` — vLLM offline engine (paged attention, continuous
  batching). GPU only. Imported lazily; raises a clear error when vLLM is
  not installed instead of pretending to work.

Both return (text, prompt_tokens, completion_tokens, generate_seconds).
"""

from __future__ import annotations

import time
from typing import Protocol

import torch

from . import config


class Backend(Protocol):
    name: str

    def generate(
        self, prompt: str, max_new_tokens: int, temperature: float
    ) -> tuple[str, int, int, float]:
        ...


class TransformersBackend:
    """Hugging Face generate() loop, chat-template aware."""

    name = "transformers"

    def __init__(self, model_id: str = config.MODEL_ID) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # float32 is the safe CPU default; on a GPU host this is
        # float16. bfloat16 on CPU is only used when explicitly asked for
        # via MODEL_DTYPE below, to avoid silent slowdowns.
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype
        ).to(self.device)
        self.model.eval()

    def _render(self, prompt: str) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            messages = [{"role": "user", "content": prompt}]
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return prompt

    def generate(
        self, prompt: str, max_new_tokens: int, temperature: float
    ) -> tuple[str, int, int, float]:
        text = self._render(prompt)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        kwargs: dict = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if temperature and temperature > 0:
            kwargs["do_sample"] = True
            kwargs["temperature"] = temperature
        else:
            kwargs["do_sample"] = False
        started = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**inputs, **kwargs)
        elapsed = time.perf_counter() - started
        completion_tokens = int(out.shape[1] - prompt_tokens)
        decoded = self.tokenizer.decode(
            out[0][prompt_tokens:], skip_special_tokens=True
        )
        return decoded, prompt_tokens, completion_tokens, elapsed


class VllmBackend:
    """vLLM offline engine. GPU only; fails loudly without vLLM/CUDA."""

    name = "vllm"

    def __init__(self, model_id: str = config.MODEL_ID) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "vLLM backend requires a CUDA GPU; none was found "
                "(torch.cuda.is_available() is False)."
            )
        try:
            from vllm import LLM, SamplingParams  # type: ignore
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "vLLM is not installed. Install it on a GPU host with "
                "`pip install vllm` (see README) and set BACKEND=vllm."
            ) from exc
        self._SamplingParams = SamplingParams
        self.llm = LLM(model=model_id)
        self.tokenizer = self.llm.get_tokenizer()

    def generate(
        self, prompt: str, max_new_tokens: int, temperature: float
    ) -> tuple[str, int, int, float]:
        params = self._SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            stop_token_ids=None,
        )
        started = time.perf_counter()
        outputs = self.llm.generate([prompt], params)
        elapsed = time.perf_counter() - started
        out = outputs[0]
        prompt_tokens = len(out.prompt_token_ids)
        completion_tokens = len(out.outputs[0].token_ids)
        return out.outputs[0].text, prompt_tokens, completion_tokens, elapsed


def load_backend(name: str = config.BACKEND) -> Backend:
    if name == "vllm":
        return VllmBackend()
    if name == "transformers":
        return TransformersBackend()
    raise ValueError(f"Unknown BACKEND={name!r}; use 'transformers' or 'vllm'.")
