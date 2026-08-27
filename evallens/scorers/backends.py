"""
backends.py — where the judge's tokens actually come from.

The judge logic and the model that runs it are separated for one practical
reason: the interesting engineering in an LLM-as-a-judge is the protocol —
prompt construction, score parsing, probability weighting, position swapping —
and none of it should have to change when the model does. A judge validated
against a 1B local model and then pointed at a frontier API must be running
the same code, or the validation transfers nothing.

Three backends:

  MockBackend      deterministic, no weights, used by the test suite. It is
                   deliberately *biased* (see LengthBiasedMock) so the bias
                   detectors can be tested against a planted ground truth
                   rather than only against real data where the true answer
                   is unknown.
  OpenAICompatBackend  any OpenAI-compatible chat endpoint, including local
                   vLLM (`--api-server`), Ollama, or a hosted frontier model.
  HFLocalBackend   transformers running locally, with real token logprobs for
                   G-Eval's probability-weighted scoring.

Only MockBackend is importable without optional dependencies; the other two
import their libraries lazily so this module stays usable in a CPU-only,
no-network test environment.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol, runtime_checkable


@runtime_checkable
class JudgeBackend(Protocol):
    name: str

    def generate(self, prompt: str, max_tokens: int = 8) -> str: ...

    def token_logprobs(self, prompt: str, candidates: list[str]) -> dict[str, float] | None:
        """Log-probabilities for each candidate as the next token, or None.

        Returning None is legitimate — many API endpoints do not expose
        logprobs — and the judge falls back to parsing the generated text.
        The fallback is not equivalent, and the report says which was used.
        """


class MockBackend:
    """Deterministic pseudo-judge. Same prompt in, same score out, no model."""

    name = "mock"

    def __init__(self, seed: str = "eval-lens") -> None:
        self.seed = seed
        self.calls = 0

    def _u(self, prompt: str) -> float:
        h = hashlib.blake2b((self.seed + prompt).encode(), digest_size=8).digest()
        return int.from_bytes(h, "big") / 2 ** 64

    def generate(self, prompt: str, max_tokens: int = 8) -> str:
        self.calls += 1
        return str(1 + int(self._u(prompt) * 5))

    def token_logprobs(self, prompt: str, candidates: list[str]) -> dict[str, float] | None:
        self.calls += 1
        import math
        u = self._u(prompt)
        weights = [1.0 + 4.0 * abs(math.sin(u * 7 + i)) for i in range(len(candidates))]
        z = sum(weights)
        return {c: math.log(w / z) for c, w in zip(candidates, weights)}


class LengthBiasedMock(MockBackend):
    """A mock that scores longer summaries higher, by construction.

    This exists so the verbosity-bias detector can be validated against a
    planted effect of known sign and rough magnitude. A bias detector that has
    never been shown to fire on a bias it was told about is not a detector,
    it is a plot.
    """

    name = "mock_length_biased"

    def __init__(self, seed: str = "eval-lens", strength: float = 0.9) -> None:
        super().__init__(seed)
        self.strength = strength

    def _length_of_summary(self, prompt: str) -> int:
        # The G-Eval templates put the summary last, after a 'Summary:' marker.
        m = re.split(r"\n\s*Summary:\s*\n", prompt)
        tail = m[-1] if len(m) > 1 else prompt
        tail = re.split(r"\n\s*Evaluation Form", tail)[0]
        return len(tail.split())

    def _blend(self, prompt: str) -> float:
        """Position on [0,1): mostly length, a little deterministic noise."""
        n = self._length_of_summary(prompt)
        length_component = min(1.0, n / 120.0)       # saturates around 120 words
        return (1 - self.strength) * self._u(prompt) + self.strength * length_component

    def generate(self, prompt: str, max_tokens: int = 8) -> str:
        self.calls += 1
        return str(1 + min(4, int(self._blend(prompt) * 5)))

    def token_logprobs(self, prompt: str, candidates: list[str]) -> dict[str, float] | None:
        """The bias must live here too, or it never reaches a G-Eval judge.

        G-Eval reads the score distribution and never calls generate(). An
        earlier version of this mock planted its bias only in generate(), so
        the judge scored purely on hash noise and the controlled dose-response
        measured a slope of -0.0003 per 100 words on a judge that was supposed
        to be blatantly length-biased. The detector was right and the planted
        bias was fictional — which is the entire argument for validating a
        detector against a known effect before believing its null results.
        """
        self.calls += 1
        import math
        centre = self._blend(prompt) * (len(candidates) - 1)
        # A soft one-hot around the length-implied score, so the expectation
        # under probability-weighting moves with length rather than the mode
        # alone.
        weights = [math.exp(-((i - centre) ** 2) / 0.6) + 1e-6
                   for i in range(len(candidates))]
        z = sum(weights)
        return {c: math.log(w / z) for c, w in zip(candidates, weights)}


class OpenAICompatBackend:
    """Any OpenAI-compatible /chat/completions endpoint (vLLM, Ollama, hosted)."""

    name = "openai_compat"

    def __init__(self, model: str, base_url: str | None = None,
                 api_key: str | None = None, temperature: float = 0.0) -> None:
        from openai import OpenAI                     # lazy: optional dependency
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.name = f"openai_compat:{model}"

    def generate(self, prompt: str, max_tokens: int = 8) -> str:
        r = self.client.chat.completions.create(
            model=self.model, max_tokens=max_tokens, temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}])
        return (r.choices[0].message.content or "").strip()

    def token_logprobs(self, prompt: str, candidates: list[str]) -> dict[str, float] | None:
        r = self.client.chat.completions.create(
            model=self.model, max_tokens=1, temperature=self.temperature,
            logprobs=True, top_logprobs=20,
            messages=[{"role": "user", "content": prompt}])
        lp = r.choices[0].logprobs
        if not lp or not lp.content:
            return None
        top = {t.token.strip(): t.logprob for t in lp.content[0].top_logprobs}
        found = {c: top[c] for c in candidates if c in top}
        return found or None


class HFLocalBackend:
    """transformers on local hardware, with real next-token logprobs."""

    name = "hf_local"

    def __init__(self, model_id: str, device: str | None = None,
                 dtype: str = "auto", max_input_tokens: int = 3500) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = self._load(AutoModelForCausalLM, model_id, dtype)
        self.model.eval()
        self.model_id = model_id
        self.max_input_tokens = max_input_tokens
        self.name = f"hf_local:{model_id}"

    def _resolve_dtype(self, dtype: str):
        """Pick a dtype the GPU can actually run fast.

        "auto" honours the checkpoint's own dtype, and most recent instruct
        models ship bfloat16. Turing cards -- the T4 in free Colab -- have no
        bf16 tensor cores, so that choice is emulated and the run crawls or
        fails outright. Where bf16 is unsupported, fall back to fp16, which
        Turing does accelerate. On CPU, stay in fp32: fp16 matmul on CPU is
        slower than fp32 and on some builds unimplemented.
        """
        if dtype != "auto":
            return dtype
        if self.device.startswith("cuda") and self.torch.cuda.is_available():
            bf16 = getattr(self.torch.cuda, "is_bf16_supported", lambda: False)()
            return "auto" if bf16 else self.torch.float16
        return self.torch.float32

    def _load(self, auto_cls, model_id: str, dtype: str):
        """transformers renamed `torch_dtype` to `dtype`; accept either.

        The old name warns from 4.56 and is gone in 5.x. This repository is
        meant to run on whatever a reader's Colab installs today, so the new
        name is tried first and the old one is the fallback. Signature
        introspection does not work here -- the auto classes take **kwargs --
        so the call itself is the probe.
        """
        resolved = self._resolve_dtype(dtype)
        try:
            m = auto_cls.from_pretrained(model_id, dtype=resolved,
                                         device_map=self.device)
            self.dtype_kwarg = "dtype"
        except TypeError:
            m = auto_cls.from_pretrained(model_id, torch_dtype=resolved,
                                         device_map=self.device)
            self.dtype_kwarg = "torch_dtype"
        self.loaded_dtype = str(getattr(m, "dtype", resolved))
        return m

    def _encode(self, prompt: str):
        msgs = [{"role": "user", "content": prompt}]
        if getattr(self.tok, "chat_template", None):
            text = self.tok.apply_chat_template(msgs, tokenize=False,
                                                add_generation_prompt=True)
        else:
            text = prompt
        return self.tok(text, return_tensors="pt",
                        truncation=True, max_length=self.max_input_tokens).to(self.device)

    def generate(self, prompt: str, max_tokens: int = 8) -> str:
        enc = self._encode(prompt)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_tokens,
                                      do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][enc["input_ids"].shape[1]:],
                               skip_special_tokens=True).strip()

    def token_logprobs(self, prompt: str, candidates: list[str]) -> dict[str, float] | None:
        enc = self._encode(prompt)
        with self.torch.no_grad():
            logits = self.model(**enc).logits[0, -1]
        logprobs = self.torch.log_softmax(logits.float(), dim=-1)
        # Tokenisers disagree about whether "4" and " 4" are the same token,
        # and chat templates routinely put a space before the answer. Summing
        # the variants keeps the two backends' notion of a score token aligned;
        # without it the HF path silently loses most of its probability mass.
        # Dedup by token id. SentencePiece tokenisers with add_dummy_prefix
        # (Llama-2, Mistral, Gemma) encode "4" and " 4" to the SAME id, so
        # summing the variants blindly double-counts that candidate. The
        # inflation is not uniform across candidates, so it survives
        # renormalisation and skews the expectation.
        import math as _math
        out: dict[str, float] = {}
        for c in candidates:
            ids: set[int] = set()
            for variant in (c, f" {c}"):
                enc = self.tok.encode(variant, add_special_tokens=False)
                if len(enc) == 1:
                    ids.add(enc[0])
            if ids:
                total = sum(float(self.torch.exp(logprobs[i])) for i in ids)
                if total > 0:
                    out[c] = _math.log(total)
        return out or None


class JsonMockBackend(MockBackend):
    """A mock that speaks the JSON dialect framework judges expect.

    DeepEval's G-Eval asks the model for JSON twice: once for the evaluation
    steps it derives from the criteria, and once for the score plus reason.
    A plain-integer mock cannot exercise that path, so this backend inspects
    the prompt and answers in the right shape. It exists to test the adapter
    wiring end-to-end without a GPU — not to stand in for a real judge, whose
    scores are the entire point and cannot be mocked.
    """

    name = "mock_json"

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        self.calls += 1
        # The score prompt embeds the evaluation steps, so "steps" appears in
        # both. The discriminator is which key the requested JSON schema names.
        if '"score"' not in prompt:
            return ('{"steps": ["Read the source document.", '
                    '"Read the summary and compare it to the source.", '
                    '"Assign a score against the stated criterion."]}')
        score = 1 + int(self._u(prompt) * 10)        # 1..10, DeepEval's usual scale
        return ('{"score": %d, "reason": "Deterministic mock verdict for '
                'adapter testing; not a quality judgment."}' % score)
