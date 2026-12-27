"""Shared by the LoRA scripts. Every LoRA is a project: a folder in projects/."""
import hashlib, json, os, re, sys
from pathlib import Path
from types import SimpleNamespace

# Transformers otherwise fetches optional speed-up code while loading a model, and that code needs packages
# setup doesn't install (triton). Set here because every script imports this file before Transformers.
os.environ["USE_HUB_KERNELS"] = "NO"

ROOT = Path(__file__).resolve().parent.parent
PROJECTS = ROOT / "projects"
BASE = "Qwen/Qwen3-8B"
NO_LOOPS = {"repetition_penalty": 1.1, "no_repeat_ngram_size": 16}     # a small LoRA can otherwise repeat a phrase forever


def project_paths(name):
    p = PROJECTS / name
    return SimpleNamespace(
        name=name, root=p, docs=p / "documents.json", model=p / "model.json", chat=p / "chat.json", data=p / "data", out=p / "out",
        own=p / "data" / "own_examples.jsonl",              # pairs added on the Questions tab
        talk=p / "data" / "chat_examples.jsonl",            # short spoken replies, from make_chats.py
        ask=p / "compare_questions.txt", adapter=p / "out" / "adapter",
        metrics=p / "out" / "metrics.jsonl", compare=p / "out" / "compare.md")


def project_name(text):
    """A project name that's safe as a folder and file name, or an error."""
    name = re.sub(r"\s+", "-", text.strip())
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,49}", name) or \
            re.fullmatch(r"(con|prn|aux|nul|com\d|lpt\d)", name, re.I):
        raise ValueError("Use letters, numbers, spaces, - and _ (up to 50), starting with a letter or number.")
    return name


def _current():
    """The project given by --project NAME, or by the page through LORA_PROJECT."""
    if "--project" in sys.argv[:-1]:
        i = sys.argv.index("--project")
        name = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    else:
        name = os.environ.get("LORA_PROJECT", "")
    return project_name(name) if name else ""


P = project_paths(_current())


def project_base(p=P):
    """The model chosen for this project."""
    return json.loads(p.model.read_text(encoding="utf-8"))["id"] if p.model.exists() else BASE


def adapter_base(p=P):
    """The model the saved adapter was trained on."""
    f = p.adapter / "adapter_config.json"
    return json.loads(f.read_text(encoding="utf-8"))["base_model_name_or_path"] if f.exists() else project_base(p)


def strength(p=P):
    """How much of the LoRA to use in chat and voice: 1 is as trained, 0 is the original model."""
    try:
        return min(1.0, max(0.0, float(json.loads(p.chat.read_text(encoding="utf-8"))["strength"])))
    except (OSError, ValueError, KeyError, TypeError):
        return 1.0


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, path)


def need_project():
    if not P.name:
        raise SystemExit("Say which project: --project NAME")


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def passage_key(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def talk(p=P):
    """The chat examples by key: a passage's key, or the message itself for small talk."""
    return {r["key"]: r for r in read(p.talk)} if p.talk.exists() else {}


def training_rows(split, p=P):
    """What the LoRA learns from. Once there are chat examples, questions get those short replies, and
    passages go back to their writing prompts, so being asked something no longer means writing a document."""
    chats, rows = talk(p), []
    writing = {r["answer"]: r["user"] for r in read(p.data / f"{split}.jsonl") if r["kind"] == "draft"}
    for r in read(p.data / f"chat_{split}.jsonl"):
        talked = chats and r["kind"] == "question"
        c = chats.get(passage_key(r["answer"])) if talked else None
        rows.append(r | {"user": writing.get(r["answer"], r["user"]), "kind": "draft"} if talked else r)
        if c and c["answer"].strip():
            rows.append(r | {"answer": c["answer"].strip(), "kind": "reply"})
    if split == "train":
        rows += [c | {"authorship": "solo"} for c in chats.values() if c["kind"] != "reply" and c["answer"].strip()]
        rows += read(p.own) if p.own.exists() else []
    return rows


def load_base(name, four_bit=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    kw = {}
    if four_bit:
        if not torch.cuda.is_available():
            raise SystemExit("PyTorch can't see the NVIDIA GPU. Update the driver, then run setup again.")
        kw = {"device_map": {"": 0}, "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)}
    tok = AutoTokenizer.from_pretrained(name)
    end = reply_format(tok)[1]                                    # first, so a bad format fails before the big download
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa", **kw)
    stops = model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, list) else [stops] if stops is not None else [])
    first = tok(end, add_special_tokens=False)["input_ids"][0]
    if first in tok.all_special_ids or first in tok.added_tokens_decoder:
        stops.add(first)
    model.generation_config.eos_token_id = sorted(stops)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return model, tok


def reply_format(tok):
    """What this model's chat format puts just before and after a reply, such as "" and <|im_end|>."""
    if not tok.chat_template:
        raise SystemExit("This model has no chat format. Choose an Instruct or chat version.")
    mark = "REPLYGOESHERE"
    talk = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": mark}]
    text = tok.apply_chat_template(talk, tokenize=False, enable_thinking=False)
    asked = prompt_text(tok, "Hi")
    if asked.rfind("<think>") > asked.rfind("</think>"):
        raise SystemExit("This model always thinks aloud before answering, so it can't be trained here. Choose another.")
    if text.count(mark) != 1 or not text.split(mark)[1].strip() or not text.startswith(asked):
        raise SystemExit("This model's chat format can't be used for training here. Choose another model.")
    before, after = text.split(mark)
    return before[len(asked):], after


def prompt_text(tok, user):
    """The chat prompt (one message, or a whole conversation) exactly as the finished model will see it (thinking off, no system message)."""
    turns = [{"role": "user", "content": user}] if isinstance(user, str) else user
    return tok.apply_chat_template(turns, tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def generate(model, tok, user, max_new=400, sample=True):
    import torch
    ids = tok(prompt_text(tok, user), return_tensors="pt", add_special_tokens=False,
              return_token_type_ids=False).to(model.device)
    how = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20, **NO_LOOPS} if sample else {"do_sample": False}
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **how)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
