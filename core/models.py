from __future__ import annotations

from dataclasses import dataclass
import inspect

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


@dataclass
class ModelOutput:
    logits: torch.Tensor


class CausalLMWrapper:
    def __init__(self, model_name: str, device: str = "cpu", dtype: str | None = None):
        """dtype: "fp32" | "fp16" | "bf16". Default: fp16 on cuda/mps, fp32 on cpu."""
        self.model_name = model_name
        self.device = device
        self.cache = None

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})

        load_kwargs = {"low_cpu_mem_usage": True}

        if dtype is None:
            dtype = "fp32" if device == "cpu" else "fp16"
        load_kwargs["torch_dtype"] = _DTYPES[dtype]

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

        if self.model.config.pad_token_id is None and self.tokenizer.pad_token_id is not None:
            self.model.config.pad_token_id = self.tokenizer.pad_token_id

        self.model.eval()
        self.model.to(device)
        self._init_cache_api()

    @classmethod
    def from_model(cls, model, tokenizer, device: str = "cpu", name: str = "custom"):
        """Wrap an already-built model (used by the tests, which use tiny random models)."""
        self = cls.__new__(cls)
        self.model_name = name
        self.device = device
        self.cache = None
        self.tokenizer = tokenizer
        self.model = model.eval().to(device)
        self._init_cache_api()
        return self

    # ---- real KV cache -------------------------------------------------
    def _init_cache_api(self) -> None:
        # transformers renamed the forward() kwarg from `past_key_values` to `cache` in
        # some model classes; pick whichever this model accepts.
        params = inspect.signature(self.model.forward).parameters
        self._cache_kwarg = "past_key_values" if "past_key_values" in params else "cache"

    def reset_cache(self) -> None:
        self.cache = DynamicCache()

    @property
    def cache_len(self) -> int:
        return 0 if self.cache is None else int(self.cache.get_seq_length())

    @torch.no_grad()
    def forward_cached(self, new_ids: torch.Tensor) -> torch.Tensor:
        """Run only `new_ids` through the model, appending their K/V to the cache.

        Returns logits of shape (1, len(new_ids), vocab)."""
        if self.cache is None:
            self.reset_cache()
        out = self.model(input_ids=new_ids, use_cache=True, **{self._cache_kwarg: self.cache})
        return out.logits

    def crop_cache(self, new_len: int) -> None:
        """Roll the cache back to its first `new_len` positions (speculation rollback)."""
        remove = self.cache_len - new_len
        if remove < 0:
            raise ValueError("cannot crop to a length longer than the cache")
        if remove > 0:
            # A negative argument means "remove this many tokens" in both old and new transformers.
            self.cache.crop(-remove)

    def encode(self, text: str) -> torch.Tensor:
        enc = self.tokenizer(text, return_tensors="pt")
        return enc["input_ids"].to(self.device)

    def decode(self, input_ids: torch.Tensor) -> str:
        if input_ids.dim() == 2:
            input_ids = input_ids[0]
        return self.tokenizer.decode(input_ids, skip_special_tokens=True)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> ModelOutput:
        out = self.model(input_ids=input_ids)
        return ModelOutput(logits=out.logits)

    @torch.no_grad()
    def greedy_next_token(self, input_ids: torch.Tensor) -> int:
        out = self.model(input_ids=input_ids)
        next_token_logits = out.logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1).item()
        return next_token

    @torch.no_grad()
    def verify_block(self, prefix_ids: torch.Tensor, draft_ids: list[int]) -> list[int]:
        if len(draft_ids) == 0:
            return []

        draft_tensor = torch.tensor([draft_ids], device=self.device, dtype=prefix_ids.dtype)
        full_input = torch.cat([prefix_ids, draft_tensor], dim=1)

        out = self.model(input_ids=full_input)
        logits = out.logits
        n = prefix_ids.shape[1]

        predictions = []
        for i in range(len(draft_ids)):
            pos = n - 1 + i
            token_id = torch.argmax(logits[:, pos, :], dim=-1).item()
            predictions.append(token_id)

        return predictions