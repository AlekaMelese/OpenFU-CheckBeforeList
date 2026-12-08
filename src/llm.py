"""Generator wrapper (greedy decoding, text only, as in the paper) and an offline stand-in for the demo."""
from __future__ import annotations


def load_prompt(path: str) -> tuple[str, str]:
    text = open(path, encoding="utf-8").read()
    system = text.split("### SYSTEM\n", 1)[1].split("\n### USER", 1)[0].strip()
    user = text.split("### USER\n", 1)[1].strip()
    return system, user


def fill(template: str, **fields) -> str:
    """Replace {NAME} placeholders; record text is inserted as given."""
    for k, v in fields.items():
        template = template.replace("{" + k.upper() + "}", str(v))
    return template


def messages(system: str, user: str) -> list[dict]:
    out = [{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []
    return out + [{"role": "user", "content": [{"type": "text", "text": user}]}]


class LLM:
    """Any generator from the paper, loaded with Hugging Face Transformers in bfloat16 (text only)."""

    def __init__(self, model_id: str):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto").eval()

    def __call__(self, msgs: list[dict], max_new_tokens: int = 1024) -> str:
        x = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                          return_dict=True, return_tensors="pt").to(self.model.device)
        n_in = x["input_ids"].shape[-1]
        with self.torch.inference_mode():
            ids = self.model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.decode(ids[0, n_in:], skip_special_tokens=True)


class EchoLLM:
    """Offline stand-in: returns the scripted answer whose key occurs in the prompt (first match)."""

    def __init__(self, answers: dict[str, str]):
        self.answers = answers

    def __call__(self, msgs: list[dict], max_new_tokens: int = 1024) -> str:
        text = msgs[-1]["content"][-1]["text"]
        for key, answer in self.answers.items():
            if key in text:
                return answer
        return "{}"
