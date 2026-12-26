"""Who made a model and how far to trust it, from Hugging Face's own details plus the lists below.
Adapted from opStudio. The rating says where a model came from, not how it behaves."""
import html

# Organisations that create models: Hugging Face account -> name to show.
MAKERS = {
    "Qwen": "Qwen (Alibaba)",
    "google": "Google",
    "meta-llama": "Meta",
    "mistralai": "Mistral AI",
    "microsoft": "Microsoft",
    "deepseek-ai": "DeepSeek",
    "openai": "OpenAI",
    "ibm-granite": "IBM",
    "nvidia": "NVIDIA",
    "HuggingFaceTB": "Hugging Face",
    "allenai": "Ai2",
    "tiiuae": "TII (Falcon)",
    "zai-org": "Z.ai (GLM)",
    "THUDM": "Zhipu AI (GLM)",
    "moonshotai": "Moonshot AI (Kimi)",
    "MiniMaxAI": "MiniMax",
    "openbmb": "OpenBMB (MiniCPM)",
    "CohereLabs": "Cohere",
    "CohereForAI": "Cohere",
    "LiquidAI": "Liquid AI",
    "black-forest-labs": "Black Forest Labs",
    "stabilityai": "Stability AI",
    "apple": "Apple",
    "ServiceNow-AI": "ServiceNow",
    "internlm": "Shanghai AI Lab (InternLM)",
    "baidu": "Baidu (ERNIE)",
    "tencent": "Tencent",
    "ByteDance-Seed": "ByteDance",
    "swiss-ai": "Swiss AI (Apertus)",
    "jinaai": "Jina AI",
    "nomic-ai": "Nomic AI",
    "BAAI": "BAAI",
    "mixedbread-ai": "Mixedbread",
    "Alibaba-NLP": "Alibaba",
    "Wan-AI": "Wan (Alibaba)",
}

# Well-known publishers who re-upload the makers' originals.
REPUBLISHERS = {"unsloth", "NousResearch"}

# When a repo doesn't list its base model: a word in the name -> the likely maker.
NAME_HINTS = [
    ("qwen", "Qwen"), ("qwq", "Qwen"), ("gemma", "google"), ("gpt-oss", "openai"),
    ("deepseek", "deepseek-ai"), ("magistral", "mistralai"), ("ministral", "mistralai"),
    ("devstral", "mistralai"), ("codestral", "mistralai"), ("mistral", "mistralai"),
    ("phi-", "microsoft"), ("granite", "ibm-granite"), ("nemotron", "nvidia"),
    ("smollm", "HuggingFaceTB"), ("olmo", "allenai"), ("falcon", "tiiuae"),
    ("glm", "zai-org"), ("minicpm", "openbmb"), ("kimi", "moonshotai"),
    ("flux", "black-forest-labs"), ("llama", "meta-llama"),
]

# Names that mean safety training was removed or the model is tuned for unsafe use.
RED_FLAGS = ["abliterated", "uncensored", "decensored", "unfiltered", "jailbreak",
             "nsfw", "erotic", "lewd", "heretic"]

LEVELS = {   # key -> (label, emoji, colour)
    "trusted": ("Trusted source", "✅", "34,197,94"),
    "review": ("Review", "⚠️", "234,179,8"),
    "caution": ("Caution", "⛔", "239,68,68"),
    "unknown": ("Unknown", "❔", "148,163,184"),
}


def base_model(tags):
    """(base repo, relation) from tags like 'base_model:finetune:Qwen/Qwen3-8B-Base'."""
    base = relation = None
    for t in tags:
        parts = t.split(":")
        if parts[0] == "base_model" and len(parts) == 3:
            relation, base = parts[1], parts[2]
        elif parts[0] == "base_model" and len(parts) == 2 and base is None:
            base = parts[1]
    return base, relation


def describe(m, security=None):
    """Where a model from models.describe came from: maker, rating and the reasons for it."""
    repo, tags = m["id"], m["tags"]
    if m["license"] == "local folder":
        return {"maker": "Local", "guessed": False, "uploader": "", "level": "unknown", "good": [], "bad": [], "notes": [],
                "warn": ["A folder on this computer, so its origin can't be checked"]}
    uploader, name = repo.split("/")
    base, relation = base_model(tags)
    base_org, base_name = base.split("/") if base and base.count("/") == 1 else (None, None)
    org = uploader if uploader in MAKERS else base_org if base_org in MAKERS else None
    guessed = org is None
    if guessed:
        org = next((o for word, o in NAME_HINTS if word in name.lower()), None)
    good, warn, bad, notes = [], [], [], []
    official = uploader in MAKERS
    if official:
        good.append(f"Published by the model's maker ({MAKERS[uploader]})")
    elif uploader in REPUBLISHERS:
        good.append(f"Published by {uploader}, a well-known source")
    else:
        warn.append(f"Uploaded by {uploader}, not a known publisher")
    if not official:
        if not base:
            warn.append("No base model listed, so its origin can't be checked")
        elif base_org not in MAKERS:
            warn.append(f"Based on {base}, a community version rather than the maker's original")
        elif uploader in REPUBLISHERS and base_name.lower() == name.lower():
            good.append(f"A copy of the original {base}")
        else:
            warn.append(f"A modified version ({relation or 'derived'}) of {base}, so it may behave differently")

    hits = []                                                   # (word, where it was found)
    for word in RED_FLAGS:
        tag = next((t for t in tags if word in t.lower()), None)
        where = "its name" if word in repo.lower() else f"its base model {base}" if base and word in base.lower() else \
            f'its tag "{tag}"' if tag else ""
        if where:
            hits.append(f'"{word}" in {where}')
    if hits:
        bad.append(f"Safety training removed or weakened ({'; '.join(hits)}): it may produce harmful content the original "
                   "would refuse")
    if m["downloads"] < 1000 and not official:
        warn.append(f"Few downloads ({m['downloads']}), so few people have tried it")
    if isinstance(security, dict) and security.get("filesWithIssues"):
        names = [i["path"] for i in security["filesWithIssues"] if isinstance(i, dict) and i.get("path")]
        bad.append("Hugging Face's security scanner flagged files here" + (f": {', '.join(names[:3])}" if names else "")
                   + ". Look at them on huggingface.co first")
    elif isinstance(security, dict) and security.get("scansDone"):
        good.append("Hugging Face's security scan found no issues")

    low = m["license"].lower()
    if "nc" in low.split("-") or "non-commercial" in low:
        notes.append(f"License {m['license']}: non-commercial use only. That normally covers a LoRA trained on it too")
    elif low in ("other", "unknown", "license not stated"):
        notes.append("Custom or missing license: read the model's page before using it")
    else:
        notes.append(f"License: {m['license']}")
    if m["gated"]:
        notes.append("🔒 You must accept its license on Hugging Face and sign in below")
    if name.lower().endswith("-base"):
        notes.append("Not tuned for chat, so it's a weaker start for a chatbot")
    return {"maker": MAKERS.get(org, "Unknown"), "guessed": guessed and org is not None, "uploader": uploader, "base": base,
            "level": "caution" if bad else "review" if warn else "trusted", "good": good, "warn": warn, "bad": bad,
            "notes": notes}


def _chip(text, rgb):
    return (f'<span style="display:inline-block;padding:2px 10px;border-radius:999px;font-size:.85em;font-weight:600;'
            f'background:rgba({rgb},.15);border:1px solid rgba({rgb},.6)">{html.escape(text)}</span>')


def card(m, facts):
    """The chosen model: rating, origin, facts and the reasons."""
    i = m["info"]
    label, _, rgb = LEVELS[i["level"]]
    esc = html.escape
    origin = f"Probably from a <b>{esc(i['maker'])}</b> model (guessed from its name)" if i["guessed"] else \
        f"Made by <b>{esc(i['maker'])}</b>"
    if i["uploader"] and MAKERS.get(i["uploader"]) != i["maker"]:
        origin += f" · uploaded by <b>{esc(i['uploader'])}</b>"
    if i["uploader"]:
        origin += (f' · {m["downloads"]:,} downloads in the last month · {m["likes"]:,} likes · '
                   f'<a href="https://huggingface.co/{esc(m["id"])}" target="_blank" rel="noopener">model page ↗</a>')
    why = ""
    if i["bad"]:
        why = ('<div style="background:rgba(239,68,68,.12);border-left:4px solid rgb(239,68,68);border-radius:6px;'
               'padding:6px 10px;margin:6px 0"><b>⛔ Why it\'s rated Caution</b><br>' + "<br>".join(map(esc, i["bad"])) + "</div>")
    rows = [("!", r) for r in i["warn"]] + [("✓", r) for r in i["good"]] + [("ℹ", r) for r in i["notes"]]
    return (f'<div style="border:1px solid rgba(128,128,128,.35);border-radius:10px;padding:10px 14px;margin:4px 0">'
            f'<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:6px"><b>{esc(m["id"])}</b>'
            f'{_chip("🛡 " + label, rgb)}</div>{why}<div>{origin}</div><div style="margin:4px 0">{esc(facts)}</div>'
            '<ul style="margin:4px 0 0;padding:0;list-style:none">'
            + "".join(f"<li><b>{mark}</b> {esc(r)}</li>" for mark, r in rows) + "</ul></div>")
