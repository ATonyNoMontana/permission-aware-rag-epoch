"""Optional answer-quality helpers (extractive QA with a small instruction-tuned LLM).

Used only by experiments/exp07_answer_quality.py; requires transformers and a GPU. Not covered by the tests.
"""
from __future__ import annotations
import collections, re, string


def load_llm(model_id: str = "Qwen/Qwen2.5-3B-Instruct", four_bit: bool = False):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_id)
    kw = dict(device_map="cuda")
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    else:
        kw["torch_dtype"] = torch.float16
    return tok, AutoModelForCausalLM.from_pretrained(model_id, **kw)


def generate(tok, lm, question: str, context: list[str], max_new_tokens: int = 24) -> str:
    prompt = ("Answer using ONLY the context. Reply with a short answer (a few words). "
              "If the context is insufficient reply exactly: INSUFFICIENT\n\nContext:\n" + "\n".join(context) +
              f"\n\nQuestion: {question}\nAnswer:")
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt")
    ids = (ids["input_ids"] if hasattr(ids, "keys") else ids).to("cuda")   # newer transformers return a BatchEncoding
    out = lm.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def _norm(s: str) -> str:
    s = s.lower(); s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred: str, gold: str) -> float:
    p, g = _norm(pred).split(), _norm(gold).split()
    c = sum((collections.Counter(p) & collections.Counter(g)).values())
    if not p or not g or c == 0:
        return 0.0
    pr, rc = c / len(p), c / len(g)
    return 2 * pr * rc / (pr + rc)
