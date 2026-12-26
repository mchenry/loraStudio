"""Finding base models on Hugging Face and judging whether they can be trained on this GPU."""
import html, json, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import httpx
import modelinfo
from common import BASE, ROOT

HF = "https://huggingface.co"
# Families whose training, reply format, chat and merge were tested. Value: are the input and
# output embeddings shared when the config doesn't say?
FAMILIES = {"qwen3": False, "qwen2": False, "llama": False, "mistral": False, "gemma2": True, "gemma3_text": True,
            "phi3": False, "granite": False, "smollm3": True}
FAMILY_NAMES = "Qwen 2.5 and 3, Llama, Mistral, Gemma 2, Gemma 3 1B, Phi-3 and Phi-4, Granite 3 and SmolLM3"
DEFAULT_GPU_GB = 10.0
DESKTOP_GB = 0.8                # what Windows and other apps typically hold


def token():
    try:
        from huggingface_hub import get_token
        return get_token()
    except ImportError:
        return None


def fetch(path, **params):
    t = token()
    r = httpx.get(HF + path, params=params, timeout=20, follow_redirects=True,
                  headers={"Authorization": f"Bearer {t}"} if t else {})
    r.raise_for_status()
    return r.json()


def training_gb(params, cfg):
    """Rough GPU memory (GB) to train at the default settings: rank 16, 1,024 tokens."""
    hidden, vocab, layers = (cfg.get(k) for k in ("hidden_size", "vocab_size", "num_hidden_layers"))
    if not (hidden and vocab and layers):
        return (params * 0.85 + 1.6e9) / 2**30              # config not readable, e.g. license not accepted
    tied = cfg.get("tie_word_embeddings")
    tied = FAMILIES.get(cfg.get("model_type"), False) if tied is None else tied
    embed = hidden * vocab * (1 if tied else 2)
    need = max(params - embed, 0) * 0.53 + embed * 2        # layers in 4-bit, embeddings in 16-bit
    need += layers * hidden * 9 * 16 * 16                   # the LoRA, its gradients and optimizer
    need += layers * hidden * 1024 * 2 + vocab * 512 * 12   # checkpoints, scores for the answer
    return (need + 0.6e9) / 2**30


def fit(need, gpu_gb):
    room = (gpu_gb or DEFAULT_GPU_GB) - DESKTOP_GB
    if need <= room * 0.8:
        return "🟢", "should fit"
    return ("🟡", "tight; use Test that it fits") if need <= room else ("🔴", "too big for this GPU")


def why_not(m):
    """Why a search result can't be trained here, or ''."""
    cfg, tags, name = m["cfg"], m["tags"], m["id"].lower()
    if "gguf" in tags or name.endswith("gguf"):
        return "GGUF: compressed for running, not training"
    if cfg.get("quantization_config") or "mlx" in tags or re.search(r"-(awq|gptq|fp8|int4|int8|bnb-4bit)\b", name):
        return "already compressed; use the original version"
    if m["pipeline"] not in (None, "text-generation"):
        return ("takes images or sound as well as text; not supported here yet" if "any" in m["pipeline"] or "image-text" in m["pipeline"]
                else f"not a chat model ({m['pipeline']})")
    if cfg.get("model_type") not in FAMILIES:
        return f"design not supported here ({cfg.get('model_type') or 'unknown'})"
    if not m["params"]:
        return "no standard weight files"
    if not m["chat"]:
        return "no chat format; look for an Instruct version"
    if re.search(r"guard|reward|embedding|rerank", name):
        return "made to check or score text, not to chat"
    if re.search(r"thinking|-r1\b|reasoning", name):
        return "always thinks aloud before answering"
    return ""


def describe(raw):
    cfg = raw.get("config") or {}
    tc = cfg.get("tokenizer_config") or {}
    return {"id": raw["id"], "cfg": cfg, "tags": raw.get("tags") or [], "pipeline": raw.get("pipeline_tag"),
            "params": (raw.get("safetensors") or {}).get("total") or 0, "gated": bool(raw.get("gated")),
            "license": (raw.get("cardData") or {}).get("license") or "license not stated",
            "downloads": raw.get("downloads") or 0, "likes": raw.get("likes") or 0, "chat": bool(tc.get("chat_template") or cfg.get("chat_template_jinja"))}


EXPAND = ["config", "safetensors", "gated", "cardData", "downloads", "likes", "tags", "pipeline_tag"]


def local_model(path):
    """A model folder on this computer."""
    p = Path(path).expanduser()
    p = p if p.is_absolute() else ROOT / p
    if not (p / "config.json").is_file():
        return None
    cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
    tc = p / "tokenizer_config.json"
    chat = (p / "chat_template.jinja").exists() or (tc.exists() and "chat_template" in tc.read_text(encoding="utf-8"))
    return {"id": path, "cfg": cfg, "tags": [], "pipeline": None, "gated": False, "license": "local folder", "downloads": 0, "likes": 0,
            "params": sum(f.stat().st_size for f in p.glob("*.safetensors")) // 2, "chat": chat}


_details = {}                                                   # repo -> (time, details), reused for ten minutes


def details(repo):
    """(download size in bytes, security scan) of a repo; zeros and None if Hugging Face doesn't say."""
    hit = _details.get(repo)
    if hit and time.time() - hit[0] < 600:
        return hit[1]
    try:
        d = fetch(f"/api/models/{repo}", blobs="true", securityStatus="true")
    except (httpx.HTTPError, ValueError):
        return 0, None
    files = [f for f in d.get("siblings") or [] if re.fullmatch(r"model[^/]*\.safetensors", f["rfilename"])]
    found = sum(f.get("size") or 0 for f in files), d.get("securityRepoStatus")
    _details[repo] = (time.time(), found)
    return found


def finish(m, gpu_gb):
    m["why"] = why_not(m)
    if not m["why"]:
        m["bytes"], scan = (0, None) if m["license"] == "local folder" else details(m["id"])
        m["bytes"] = m["bytes"] or m["params"] * 2
        m["info"] = modelinfo.describe(m, scan)
        if "hidden_size" not in m["cfg"]:
            try:
                m["cfg"] = m["cfg"] | fetch(f"/{m['id']}/resolve/main/config.json")
            except (httpx.HTTPError, ValueError):
                pass
        m["need"] = training_gb(m["params"], m["cfg"])
        m["icon"], m["fit"] = fit(m["need"], gpu_gb)
    return m


def look_up(name, gpu_gb):
    """One model by exact name or folder, or None."""
    m = local_model(name)
    if not m and re.fullmatch(r"[\w.-]+/[\w.-]+", name):
        try:
            m = describe(fetch(f"/api/models/{name}", **{"expand[]": EXPAND}))
        except httpx.HTTPStatusError:
            return None
    return finish(m, gpu_gb) if m else None


def search(query, gpu_gb):
    """(models that can be trained, models that can't), most downloaded first."""
    query = re.sub(r"^https?://huggingface\.co/", "", query.strip().strip('"')).rstrip("/")
    exact = look_up(query, gpu_gb) if query else None
    rows = [] if exact and exact["license"] == "local folder" else fetch("/api/models", **{
        "search": query or "instruct", "pipeline_tag": "text-generation", "filter": "safetensors",
        "sort": "downloads", "direction": -1, "limit": 40, "expand[]": EXPAND})
    found = [describe(r) for r in rows if not exact or r["id"] != exact["id"]]
    with ThreadPoolExecutor(8) as pool:
        found = ([exact] if exact else []) + list(pool.map(lambda m: finish(m, gpu_gb), found))
    return [m for m in found if not m["why"]], [m for m in found if m["why"]]


def size(params):
    return f"{params / 1e9:.1f}B" if params >= 9.995e8 else f"{params / 1e6:.0f}M"


def count(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1000 else str(n)


def facts(m):
    return (f"{size(m['params'])} parameters · {m['bytes'] / 1e9:.1f} GB to download · {m['icon']} training needs about "
            f"{m['need']:.1f} GB of GPU memory, {m['fit']}")


COLUMNS = {"🛡": 4, "Model": 29, "By": 11, "Params": 8, "Download": 10, "Training needs": 13, "License": 12, "⬇": 7, "♥": 6}


def best(found):
    """The biggest trusted chat model that should fit, or None."""
    ok = [m for m in found if m["icon"] == "🟢" and m["info"]["level"] == "trusted" and not m["id"].lower().endswith("-base")]
    return max(ok, key=lambda m: m["params"], default=None)


def table(found, picked=""):
    star, rows = best(found), []
    for m in found:
        i = m["info"]
        cells = [modelinfo.LEVELS[i["level"]][1], ("★ " if m is star else "") + m["id"],
                 i["maker"].split(" (")[0] + ("?" if i["guessed"] else ""), size(m["params"]), f"{m['bytes'] / 1e9:.1f} GB",
                 f"{m['icon']} {m['need']:.1f} GB", m["license"] + (" 🔒" if m["gated"] else ""), count(m["downloads"]),
                 count(m["likes"])]
        name = html.escape(m["id"], quote=True)
        rows.append(f'<tr tabindex="0" data-pick="{name}"{" class=sel" if m["id"] == picked else ""}>'
                    + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>")
    return ("<table class='ls-table'><caption>Most downloaded first. Click a row to see more and choose it.</caption><colgroup>"
            + "".join(f'<col style="width:{w}%">' for w in COLUMNS.values()) + "</colgroup><thead><tr>"
            + "".join(f"<th>{h}</th>" for h in COLUMNS) + f"</tr></thead><tbody>{''.join(rows)}</tbody></table>")


def check_access(m):
    """'' if the weights can be downloaded, or what to do first."""
    if not m["gated"]:
        return ""
    page = f"{HF}/{m['id']}"
    if not token():
        return f"This model needs a Hugging Face account. Open {page}, accept its license, then sign in below."
    try:
        fetch(f"/{m['id']}/resolve/main/config.json")
        return ""
    except httpx.HTTPStatusError:
        return f"Your account doesn't have access yet. Open {page} and accept its license, then try again."
    except httpx.HTTPError as e:
        return f"Couldn't check access: {e}"


def project_model(p):
    """The base model chosen for a project."""
    try:
        return json.loads(p.model.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"id": BASE, "params": 8190735360, "need": 0}
