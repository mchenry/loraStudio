"""LoRA Studio: a browser page that trains a LoRA on a folder of documents, then compares it,
chats with it and exports it. Each LoRA is a project in projects/."""
import argparse, collections, json, os, queue, re, signal, subprocess, sys, threading, time, webbrowser
from pathlib import Path
import gradio as gr
import httpx
import pandas as pd
import appversion
import modelinfo
import models
import voice
import winjob
from common import PROJECTS, ROOT, adapter_base, project_base, project_name, project_paths, passage_key, read, strength, talk, write_rows
from export import QUANTS
from pickfolder import pick_folder

HERE = Path(__file__).resolve().parent
PYTHON = os.environ.get("LORA_PYTHON", sys.executable).replace("pythonw.exe", "python.exe")
CPU = ["--no-4bit"] if os.environ.get("LORA_CPU") else []        # for testing without a GPU
DEMO = "--demo" in sys.argv                                       # sample replies instead of a trained LoRA
ICONS = ROOT / "assets"
LOGS, SETTINGS = ROOT / "logs", ROOT / "settings.json"
REMOVED = PROJECTS / ".removed"                                   # projects() skips names that start with a dot
CSS = """
.gradio-container { max-width: 1280px !important; width: 100% !important; margin: 0 auto !important; }
.ls-files .wrap { max-height: 360px; overflow-y: auto; flex-direction: column; flex-wrap: nowrap; }
.ls-table { width: 100%; table-layout: fixed; border-collapse: collapse; margin: 0; font-size: var(--text-sm); }
.ls-table caption { caption-side: top; text-align: left; padding-bottom: 6px; color: var(--body-text-color-subdued); }
.ls-table th, .ls-table td { padding: 6px; text-align: left; vertical-align: top; overflow-wrap: anywhere; border: none;
  border-bottom: 1px solid var(--border-color-primary); }
.ls-table tbody tr { cursor: pointer; }
.ls-table tbody tr:hover, .ls-table tbody tr:focus-visible { background: var(--background-fill-secondary); }
.ls-table tbody tr.sel { background: rgba(234,88,12,.25); font-weight: 600; }
@media (max-width: 640px) {                     /* narrow: rating, model, maker and fit; the card has the rest */
  .ls-table { table-layout: auto; }
  .ls-table col { width: auto !important; }
  .ls-table :is(th, td) { overflow-wrap: break-word; }
  .ls-table :is(th, td):is(:nth-child(4), :nth-child(5), :nth-child(7), :nth-child(8), :nth-child(9)) { display: none; }
}
#ls-title { display: flex; align-items: center; gap: 14px; }
#ls-title svg { width: 52px; height: 52px; flex: none; }
#ls-title h1 { margin: 0; font-size: 28px; line-height: 1.2; }
#ls-title p { margin: 2px 0 0; }
#ls-voice { font-size: 22px; padding: 18px; }
#ls-log textarea { font-family: ui-monospace, Consolas, monospace; font-size: 13px; }
"""
CURVES = {"training": "#f59e0b", "held-out solo": "#60a5fa", "held-out shared": "#34d399"}
DARK_JS = """() => { const u = new URL(window.location.href);
  if (u.searchParams.get("__theme") !== "light") document.body.classList.add("dark");
  const pick = (e) => {                                       // a click or Enter on a model's row goes to Python
    const tr = e.target.closest && e.target.closest(".ls-table tr[data-pick]");
    const box = document.querySelector("#ls-pick textarea, #ls-pick input");
    if (!tr || !box || (e.type === "keydown" && e.key !== "Enter")) return;
    tr.closest("table").querySelectorAll("tr.sel").forEach((r) => r.classList.remove("sel"));
    tr.classList.add("sel");
    box.value = tr.dataset.pick + "|" + Date.now();
    box.dispatchEvent(new Event("input", { bubbles: true }));
  };
  document.addEventListener("click", pick); document.addEventListener("keydown", pick); }"""


class Current:
    """The open project; `here.p` has its paths."""
    p = project_paths("")

    def open(self, name):
        self.p = project_paths(name)
        self.p.data.mkdir(parents=True, exist_ok=True)
        remember(project=name)


here = Current()


def projects():
    return sorted((d.name for d in PROJECTS.iterdir() if d.is_dir() and not d.name.startswith(".")), key=str.lower) \
        if PROJECTS.exists() else []


def remove_project(name):
    """Move a project out of the list, where it can be brought back by hand, and open another."""
    with jobs.lock:                                     # so nothing starts in the project meanwhile
        idle()
        if not name or name != here.p.name:
            raise gr.Error("Another project is open now. Press Remove again for the one you mean.")
        chat.unload()
        to = REMOVED / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
        try:
            REMOVED.mkdir(exist_ok=True)
            here.p.root.rename(to)                      # all or nothing, unlike copying and deleting
        except OSError as e:
            raise gr.Error(f"Couldn't remove {name}: {e.strerror}. Close any of its files or folders that are open, "
                           "then try again.")
        jobs.name, jobs.state = "", "idle"
        jobs.lines.clear()
        left = projects()
        if left:
            here.open(left[0])
        else:
            here.p = project_paths("")
    return to


def trained():
    return (here.p.adapter / "adapter_config.json").exists()


def spawn(args, **kw):
    env = os.environ | {"LORA_PROJECT": here.p.name, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"}
    kw |= {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    p = subprocess.Popen([PYTHON] + [str(a) for a in args], cwd=ROOT, env=env, text=True, encoding="utf-8",
                         errors="replace", stdout=subprocess.PIPE, **kw)
    winjob.adopt(p)
    return p


def kill(p):
    """Stop a worker and anything it started."""
    if p and p.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            p.kill()


class Jobs:
    """Runs one script at a time and keeps its output."""

    def __init__(self):
        self.proc, self.name, self.state = None, "", "idle"
        self.lines, self.lock = collections.deque(maxlen=400), threading.Lock()

    @property
    def busy(self):
        return self.state == "running"

    def start(self, name, *args):
        with self.lock:
            if not here.p.name:
                raise gr.Error("Create a project first.")
            if self.busy:
                raise gr.Error(f"{self.name} is still running. Stop it first, or wait.")
            chat.unload()                               # the GPU only has room for one
            self.name, self.state = name, "running"
            self.lines.clear()
            try:
                self.proc = spawn(args, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            except OSError as e:
                self.state = "failed"
                raise gr.Error(f"Couldn't start: {e}")
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _read(self, p):
        logs = LOGS / here.p.name
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / f"{self.name.lower().replace(' ', '-')}.log", "w", encoding="utf-8") as log:
            for line in p.stdout:
                line = line.rstrip()
                if not line:
                    continue
                log.write(line + "\n")
                log.flush()
                if "%|" in line and self.lines and "%|" in self.lines[-1]:
                    self.lines[-1] = line               # progress bars redraw in place
                else:
                    self.lines.append(line)
        code = p.wait()
        if self.state == "running":
            self.state = "finished" if code == 0 else "failed"

    def stop(self):
        if self.busy:
            self.state = "stopped"
            kill(self.proc)

    def status(self):
        icon = {"idle": "⚪", "running": "🟡", "finished": "🟢", "failed": "🔴", "stopped": "⚪"}[self.state]
        return f"{icon} {self.name} {self.state}" if self.name else "⚪ Nothing running"


class Chat:
    """The chat worker process."""

    def __init__(self):
        self.proc, self.out, self.tail, self.lock = None, None, None, threading.Lock()
        self.ready = self.loading = False

    @property
    def loaded(self):
        return self.ready and self.proc is not None and self.proc.poll() is None

    def load(self):
        if jobs.busy:
            raise gr.Error(f"{jobs.name} is using the GPU. Wait for it, or stop it.")
        if not trained() and not DEMO:
            raise gr.Error("No trained LoRA yet. Train one on the Train tab.")
        if self.loading:
            raise gr.Error("The model is already loading.")
        self.loading = True
        try:
            self._load()
        finally:
            self.loading = False

    def _load(self):
        self.unload()
        self.out, self.tail = queue.Queue(), collections.deque(maxlen=15)
        self.proc = spawn([HERE / "demo_worker.py"] if DEMO else [HERE / "chat_worker.py", *CPU], stderr=subprocess.STDOUT, stdin=subprocess.PIPE)
        threading.Thread(target=self._read, args=(self.proc, self.out, self.tail), daemon=True).start()
        self._next()
        self.ready = True

    @staticmethod
    def _read(p, out, tail):
        for line in p.stdout:
            if line.startswith("@@"):
                out.put(json.loads(line[2:]))
            elif line.strip():
                tail.append(line.strip())
        out.put(None)

    def _next(self):
        d = self.out.get()
        if d is None:
            raise gr.Error("The model stopped. " + " ".join(list(self.tail)[-3:]))
        return d

    def send(self, d):
        self.proc.stdin.write(json.dumps(d) + "\n")
        self.proc.stdin.flush()

    def ask(self, messages, **how):
        with self.lock:
            if not self.loaded:
                raise gr.Error("Load the model first.")
            self.send({"messages": messages, "strength": strength(here.p), **how})
            text, d = "", {}
            try:
                while not d.get("done"):
                    d = self._next()
                    if d.get("error"):
                        raise gr.Error(d["error"][:400])
                    if d.get("text"):
                        text += d["text"]
                        yield text
            finally:                                    # page closed mid-reply: clear the rest for the next one
                if not d.get("done") and self.loaded:
                    self.send({"stop": True})
                    while (d := self.out.get()) and not d.get("done"):
                        pass

    def unload(self):
        self.ready = False
        kill(self.proc)
        self.proc = None


jobs, chat = Jobs(), Chat()


def gpu_total():
    """This GPU's memory in GB, or None."""
    m = re.search(r"of ([\d.]+) GB", gpu())
    return float(m[1]) if m else None


def gpu():
    try:
        kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5, **kw).stdout.splitlines()[0]
        name, used, total = [x.strip() for x in r.split(",")]
        return f"**GPU:** {name} · {int(used) / 1024:.1f} of {int(total) / 1024:.1f} GB in use"
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return "**GPU:** no NVIDIA GPU detected"


def settings():
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def remember(**kw):
    SETTINGS.write_text(json.dumps(settings() | kw, indent=1), encoding="utf-8")


def guess_opstudio():
    saved = settings().get("opstudio")
    spots = [ROOT.parent / "opStudio", ROOT.parent / "opstudio", Path.home() / "opStudio"]
    return saved or next((str(p) for p in spots if (p / "opstudio").exists()), "")


DOC_COLS = ["File", "Title", "Type"]
COLS = ["#", "Source", "Question", "Answer (the author's words)"]
CHAT_COLS = ["#", "From", "Someone says", "The reply"]


def doc_state():
    f = here.p.docs
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"folder": "", "skip_money": False, "files": []}


def doc_table():
    return pd.DataFrame([[f["file"], f["title"], f["type"]] for f in doc_state()["files"]], columns=DOC_COLS)


def use_list():
    files = doc_state()["files"]
    return gr.CheckboxGroup([(f"{f['file']}  ·  {f['usable']:,} usable words" + (f"  ·  ⚠ {f['note']}" if f["note"] else ""),
                              f["file"]) for f in files], value=[f["file"] for f in files if f["use"]])


def shared_list():
    files = doc_state()["files"]
    return gr.CheckboxGroup([f["file"] for f in files], value=[f["file"] for f in files if not f["solo"]])


def doc_summary():
    files = [f for f in doc_state()["files"] if f["use"]]
    solo = sum(f["usable"] for f in files if f["solo"])
    both = sum(f["usable"] for f in files)
    if not files:
        return "No documents chosen yet."
    hint = " That's little to learn from; 5,000 or more is better." if both < 5000 else ""
    return f"**{len(files)}** documents chosen · **{solo:,}** words by the author alone, **{both - solo:,}** co-authored.{hint}"


def save_docs(use, shared, df, money):
    d = doc_state()
    rows = {str(r[DOC_COLS[0]]): r for _, r in df.iterrows()}
    for f in d["files"]:
        f.update(use=f["file"] in use, solo=f["file"] not in shared)
        if f["file"] in rows:
            title, kind = (str(rows[f["file"]][c]).strip() for c in DOC_COLS[1:])
            f.update(title=title or f["title"], type=kind or "document")
    d["skip_money"] = bool(money)
    tmp = here.p.docs.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, here.p.docs)


def chat_rows():
    f = here.p.data / "chat_train.jsonl"
    return read(f) if f.exists() else []


def own_count():
    return len(read(here.p.own)) if here.p.own.exists() else 0


def table():
    return pd.DataFrame([[i, r["source"], r["user"], r["answer"]] for i, r in enumerate(chat_rows())
                         if r["kind"] == "question"], columns=COLS)


def data_summary():
    rows, own = chat_rows(), own_count()
    if not rows:
        return f"No questions yet. Your own examples: **{own}**"
    asked = sum(r["kind"] == "question" for r in rows)
    return f"**{len(rows)}** training examples, **{asked}** of them questions · your own examples: **{own}**"


def idle():
    if jobs.busy:
        raise gr.Error(f"{jobs.name} is running. Wait for it, or stop it.")


def save_questions(df):
    idle()
    rows = chat_rows()
    for i, q in zip(df[COLS[0]], df[COLS[2]]):
        if str(i).strip().isdigit() and int(i) < len(rows) and str(q).strip():
            rows[int(i)]["user"] = str(q).strip()
    if rows:
        write_rows(here.p.data / "chat_train.jsonl", rows)
    return data_summary()


def chat_examples():
    """(key, kind, message, reply) as shown: the ones about the author first, then small talk, then the passages'."""
    kept = talk(here.p)
    first = [(k, r["kind"], r["user"], r["answer"]) for k, r in kept.items() if r["kind"] != "reply"]
    rows, seen = [], set()
    for split in ("train", "valid"):
        f = here.p.data / f"chat_{split}.jsonl"
        for r in read(f) if f.exists() else []:
            k = passage_key(r["answer"])
            if r["kind"] == "question" and k in kept and k not in seen:
                seen.add(k)
                rows.append((k, r["source"], r["user"], kept[k]["answer"]))
    return first + rows


def chat_table():
    return pd.DataFrame([[i, *r[1:]] for i, r in enumerate(chat_examples())], columns=CHAT_COLS)


def chat_summary():
    rows = chat_examples()
    if not rows:
        return "No chat examples yet."
    used = sum(bool(r[3].strip()) for r in rows)
    text = f"**{used}** chat examples, {len(rows) - used} blank."
    if blank := sum(r[1] == "about you" and not r[3].strip() for r in rows):
        text += f" ✍ **{blank}** at the top are about you, and only you can answer them."
    return text


def save_chats(df):
    idle()
    shown, kept = chat_examples(), talk(here.p)
    for i, said, reply in zip(df[CHAT_COLS[0]], df[CHAT_COLS[2]], df[CHAT_COLS[3]]):
        i = int(i) if str(i).strip().isdigit() else -1
        if 0 <= i < len(shown) and shown[i][2] == said:
            kept[shown[i][0]]["answer"] = "" if pd.isna(reply) else str(reply).strip()
    if kept:
        write_rows(here.p.talk, list(kept.values()))
    return chat_summary()


def add_own(q, a):
    if not here.p.name:
        raise gr.Error("Create a project first.")
    if not q.strip() or not a.strip():
        raise gr.Error("Fill in both the question and the answer.")
    row = {"source": "own", "authorship": "solo", "kind": "own", "user": q.strip(), "answer": a.strip()}
    write_rows(here.p.own, (read(here.p.own) if here.p.own.exists() else []) + [row])
    return "", "", data_summary()


def model_card():
    m = models.project_model(here.p)
    text = f"**This project's model:** {m['id']} · {models.size(m['params'])}"
    if m["need"]:
        icon, words = models.fit(m["need"], gpu_total())
        text += f" · {icon} training needs about {m['need']:.1f} GB, {words}"
    if trained() and adapter_base(here.p) != m["id"]:
        text += (f"\n\n⚠ The LoRA here was trained on **{adapter_base(here.p)}**. Compare, Chat and Export keep using "
                 "that until you train again.")
    return text


def account():
    return "Signed in to Hugging Face." if models.token() else "Not signed in. Only needed for models marked 🔒."


def show_models(good, trusted_only):
    """What to list: the note, the table, and no choice yet."""
    shown = [m for m in good if m["info"]["level"] == "trusted"] if trusted_only else good
    hidden = len(good) - len(shown)
    note = f"**{len(shown)}** models you can train" if good else "Nothing here can be trained. Try another name, such as qwen3"
    if hidden:
        note += f" ({hidden} hidden: not from a trusted source. Untick the box above to see them)"
    note += "."
    if shown:
        note += " ★ is the biggest trusted one that should fit. ⬇ = downloads in the last month, ♥ = likes."
    if not gpu_total():
        note += " No NVIDIA GPU was found, so sizes are judged for a 10 GB card."
    return note, models.table(shown) if shown else "", "", ""


def pick_model(clicked, good):
    m = next((m for m in good if m["id"] == clicked.rsplit("|", 1)[0]), None)
    return (m["id"], modelinfo.card(m, models.facts(m))) if m else ("", "")


def find_models(query, trusted_only):
    try:
        good, bad = models.search(query, gpu_total())
    except (httpx.HTTPError, ValueError) as e:
        raise gr.Error(f"Couldn't search Hugging Face: {e}")
    cant = "\n".join(f"- {m['id']}: {m['why']}" for m in bad) or "None."
    return good, cant, *show_models(good, trusted_only)


def use_model(name):
    if not here.p.name:
        raise gr.Error("Create a project first.")
    if jobs.busy:
        raise gr.Error(f"{jobs.name} is running. Wait for it, or stop it.")
    if not name:
        raise gr.Error("Search, then click a model in the list.")
    try:
        m = models.look_up(name, gpu_total())
    except (httpx.HTTPError, ValueError) as e:
        raise gr.Error(f"Couldn't reach Hugging Face: {e}")
    if not m or m["why"]:
        raise gr.Error(m["why"] if m else f"Can't find {name}.")
    problem = models.check_access(m)
    if problem:
        raise gr.Error(problem, duration=None)
    here.p.model.write_text(json.dumps({k: m[k] for k in ("id", "params", "need", "license")}), encoding="utf-8")
    if m["icon"] == "🔴":
        gr.Warning("This model will probably run out of memory on this GPU. A smaller one is safer.")
    return model_card()


def sign_in(key):
    from huggingface_hub import login
    if not key.strip():
        raise gr.Error("Paste a token first.")
    try:
        login(key.strip(), add_to_git_credential=False)
    except Exception:
        raise gr.Error("Hugging Face didn't accept that token.") from None
    return "", account()


def sign_out():
    from huggingface_hub import logout
    logout()
    return account()


def asks():
    return here.p.ask.read_text(encoding="utf-8") if here.p.ask.exists() else ""


def curve():
    """The loss chart, as SVG."""
    try:
        rows = read(here.p.metrics)
    except (OSError, ValueError):
        rows = []
    if not rows:
        return "<p>The loss chart appears here once training starts.</p>"
    w, h, left, top, bottom = 720, 300, 52, 14, 36
    xmax = max(r["step"] for r in rows) or 1
    lo, hi = min(r["loss"] for r in rows), max(r["loss"] for r in rows)
    pad = (hi - lo) * 0.08 or 0.1
    lo, hi = lo - pad, hi + pad
    x = lambda v: left + v / xmax * (w - left - 12)
    y = lambda v: top + (hi - v) / (hi - lo) * (h - top - bottom)
    out = []
    for i in range(5):
        v = lo + (hi - lo) * i / 4
        out.append(f'<line x1="{left}" x2="{w - 12}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="currentColor" opacity=".15"/>'
                   f'<text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.2f}</text>')
    for v in sorted({round(xmax * i / 4) for i in range(5)}):
        out.append(f'<text x="{x(v):.1f}" y="{h - 16}" text-anchor="middle">{v}</text>')
    legend = ""
    for kind, color in CURVES.items():
        pts = [(x(r["step"]), y(r["loss"])) for r in rows if r["kind"] == kind]
        if not pts:
            continue
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="'
                   + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>')
        if kind != "training":
            out += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.5" fill="{color}"/>' for a, b in pts]
        last = [r["loss"] for r in rows if r["kind"] == kind][-1]
        legend += f'<span style="margin-right:20px"><span style="color:{color}">●</span> {kind}: {last:.3f}</span>'
    return (f'<div><strong>Loss by step (lower is better)</strong></div><svg viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="Loss by training step" style="width:100%;font-size:12px" fill="currentColor">{"".join(out)}</svg>'
            f'<div>{legend}</div>')


def comparison():
    f = here.p.compare
    return f.read_text(encoding="utf-8") if f.exists() else "Nothing yet."


def chat_status():
    if chat.loading:
        return "🟡 Loading… the first time takes a minute or more"
    if DEMO:
        return "🟢 Demo: sample replies, not a trained LoRA" if chat.loaded else "⚪ Demo: press Load for sample replies"
    if chat.loaded:
        return f"🟢 {adapter_base(here.p)} + the {here.p.name} LoRA"
    return "⚪ Not loaded" if trained() else "⚪ No trained LoRA yet"


def voice_state():
    """What the Voice tab shows for the open project."""
    s = voice.settings(here.p)
    return (s["name"], s["voice_id"], s["model"], s["listen"], *[str(voice.face(here.p, f) or "") or None for f in voice.FACES])


def save_voice(name, voice_id, model, listen, *faces):
    if not here.p.name:
        raise gr.Error("Create a project first.")
    try:
        voice.save_settings(here.p, name, voice_id, model, listen)
        for state, f in zip(voice.FACES, faces):
            if not f or Path(f).resolve() != (here.p.root / "faces" / f"{state}.jpg").resolve():
                voice.save_face(here.p, state, f)
    except (voice.VoiceError, OSError) as e:
        raise gr.Error(str(e))
    return "🟢 Saved. Reload the voice page if it's open."


def try_voice(name, voice_id, model, listen, *faces):
    save_voice(name, voice_id, model, listen, *faces)
    try:
        return voice.speak(voice.settings(here.p), f"Hi, this is {name.strip() or 'your model'}. How can I help?")
    except voice.VoiceError as e:
        raise gr.Error(str(e))


def save_key(text):
    try:
        voice.save_key(text)
    except (voice.VoiceError, OSError) as e:
        raise gr.Error(str(e))
    return "", voice.key_note()


def plain(content):
    return content if isinstance(content, str) else "".join(c.get("text", "") for c in content if isinstance(c, dict))


def build():
    with gr.Blocks(title="LoRA Studio") as demo:
        with gr.Row():
            gr.HTML(f'<div id="ls-title">{(ICONS / "icon.svg").read_text(encoding="utf-8")}<div><h1>LoRA Studio</h1>'
                    "<p>Train a language model on a folder of documents, on this computer · version "
                    f"<code>{appversion.label()}</code></p></div></div>", padding=False)
            quit_btn = gr.Button("⏻ Quit LoRA Studio", variant="stop", size="sm", scale=0, min_width=180)
        gpu_md = gr.Markdown(gpu())
        with gr.Row():
            status_md = gr.Markdown(jobs.status())
            stop_btn = gr.Button("Stop", size="sm", scale=0, min_width=100)

        with gr.Row(equal_height=False):
            proj_dd = gr.Dropdown(projects(), value=here.p.name or None, label="Project", scale=2)
            new_name = gr.Textbox(label="New project", placeholder="A name, e.g. Blog-voice", scale=2)
            new_btn = gr.Button("Create", scale=0, min_width=100)
            rm_btn = gr.Button("Remove…", scale=0, min_width=110)
        doomed = gr.State("")
        with gr.Group(visible=False) as rm_box:
            rm_md = gr.Markdown(padding=True)
            with gr.Row():
                rm_yes = gr.Button("Remove project", variant="stop")
                rm_no = gr.Button("Cancel")

        with gr.Tab("1 · Model"):
            model_md = gr.Markdown(model_card())
            with gr.Row(equal_height=False):
                find = gr.Textbox(label="Search Hugging Face", placeholder="qwen3 4b, or an exact name or folder", scale=5)
                find_btn = gr.Button("Search", variant="primary", scale=0, min_width=140)
            gr.Markdown(f"Works with {models.FAMILY_NAMES}. 🟢 should fit this GPU, 🟡 tight, 🔴 too big. "
                                   "These are estimates for training, which needs more memory than running.")
            trusted = gr.Checkbox(True, label="Show only ✅ trusted sources (the model's maker, or a well-known copy of the original)")
            gr.Markdown("🛡 is about where a model comes from: ✅ trusted, ⚠️ review the reasons first, ⛔ caution, such as "
                        "safety training removed.")
            list_md = gr.Markdown()
            list_html = gr.HTML(container=False, padding=False)
            clicked = gr.Textbox(visible="hidden", elem_id="ls-pick")
            found_state, pick = gr.State([]), gr.State("")
            card_html = gr.HTML(container=False, padding=False)
            use_btn = gr.Button("Use this model for the project", variant="primary")
            with gr.Accordion("Found, but can't be trained here", open=False):
                cant_md = gr.Markdown("Search first.")
            with gr.Accordion("Hugging Face account", open=False):
                acct_md = gr.Markdown(account())
                gr.Markdown("Create a **read** token at <https://huggingface.co/settings/tokens>. It's saved in Hugging "
                            "Face's usual place on this computer, where other Hugging Face tools can use it too.")
                key = gr.Textbox(label="Token", type="password")
                with gr.Row():
                    in_btn = gr.Button("Sign in")
                    out_btn = gr.Button("Sign out")

        with gr.Tab("2 · Documents"):
            gr.Markdown("Choose a folder of PDF, Word (.docx), text or Markdown files in English. It works best with "
                        "one person's writing. Scanning only reads the files.")
            with gr.Row(equal_height=False):
                folder = gr.Textbox(doc_state()["folder"], label="Folder", placeholder=r"D:\writing", scale=5)
                browse_btn = gr.Button("📁 Browse…", scale=0, min_width=140)
                scan_btn = gr.Button("Scan folder", variant="primary", scale=0, min_width=140)
            docs_md = gr.Markdown(doc_summary())
            gr.Markdown("Untick anything private: a LoRA can repeat its training text word for word. Passages with email "
                        "addresses, phone numbers or US Social Security numbers are always left out.")
            use_cg = gr.CheckboxGroup(label="Learn from these documents", elem_classes=["ls-files"])
            shared_cg = gr.CheckboxGroup(label="Which are co-authored? They get less weight", elem_classes=["ls-files"])
            with gr.Accordion("Titles and types (optional)", open=False):
                gr.Markdown("These go in the training prompts. A type is a word or two, such as essay, paper or blog post. "
                            "Double-click a cell to edit it.")
                docs_df = gr.Dataframe(doc_table(), headers=DOC_COLS, interactive=True, wrap=True, max_height=360,
                                       static_columns=[0], show_label=False, column_widths=["38%", "42%", "20%"])
            money = gr.Checkbox(doc_state()["skip_money"], label="Also leave out passages with amounts of money")
            build_btn = gr.Button("Save choices and build passages", variant="primary")

        with gr.Tab("3 · Questions"):
            gr.Markdown("The answers are passages from the documents. The model writes a question for each one, so the LoRA "
                        "learns to reply in the author's words. Read the questions and fix any that don't fit.")
            q_btn = gr.Button("Write questions", variant="primary", scale=0, min_width=200)
            data_md = gr.Markdown(data_summary())
            df = gr.Dataframe(table(), headers=COLS, interactive=True, wrap=True, max_height=420, static_columns=[0, 1, 3],
                              column_widths=["6%", "18%", "32%", "44%"], show_label=False)
            with gr.Row():
                reload_btn = gr.Button("↻ Reload table")
                save_btn = gr.Button("Save my edits")
            gr.Markdown("### Chat examples\nPassages teach the LoRA to write documents. These teach it to **talk**: the model "
                        "turns each passage into a short spoken reply, and adds some small talk. The wording is partly the "
                        "model's, so read them. Double-click a reply to change it, or empty it to leave it out.")
            chats_btn = gr.Button("Write chat examples", variant="primary", scale=0, min_width=200)
            chats_md = gr.Markdown(chat_summary())
            chats_df = gr.Dataframe(chat_table(), headers=CHAT_COLS, interactive=True, wrap=True, max_height=420,
                                    static_columns=[0, 1, 2], column_widths=["6%", "18%", "32%", "44%"], show_label=False)
            with gr.Row():
                chats_reload = gr.Button("↻ Reload table")
                chats_save = gr.Button("Save my edits")
            with gr.Accordion("Add your own examples", open=True):
                gr.Markdown("Real replies teach a chatbot more than documents do. Even a few dozen help.")
                own_q = gr.Textbox(label="Someone asks")
                own_a = gr.Textbox(label="The author answers, as in a conversation", lines=4)
                own_btn = gr.Button("Add example")

        with gr.Tab("4 · Train"):
            with gr.Row():
                with gr.Column(scale=1, min_width=300):
                    base_md = gr.Markdown(f"**Model:** {project_base(here.p)}")
                    resume = gr.Checkbox(False, label="Continue from the current LoRA",
                                         info="Trains it for this many more epochs, and replaces it only if the result scores "
                                              "better. Unticked, training starts over and replaces it.")
                    epochs = gr.Slider(1, 10, 4, step=1, label="Epochs", info="Too many and it starts reciting")
                    with gr.Accordion("More settings", open=False):
                        lr = gr.Number(1e-4, label="Learning rate")
                        rank = gr.Slider(4, 64, 16, step=4, label="LoRA rank", info="Not used when continuing")
                        max_len = gr.Slider(384, 2048, 1024, step=128, label="Longest example (tokens)",
                                            info="Lower this first if memory runs out")
                    smoke_btn = gr.Button("Test that it fits")
                    train_btn = gr.Button("Train", variant="primary")
                with gr.Column(scale=2):
                    plot = gr.HTML(curve())
                    gr.Markdown("The saved LoRA is the one with the lowest loss on the writing held out for testing.")

        with gr.Tab("5 · Compare"):
            gr.Markdown("Answers the same questions with the original model and with the LoRA.")
            ask_box = gr.Textbox(asks(), label="Your questions, one per line (optional)", lines=4,
                                 info="Some questions from held-out passages are always added")
            cmp_btn = gr.Button("Run comparison", variant="primary", scale=0, min_width=200)
            cmp_md = gr.Markdown(comparison())

        with gr.Tab("6 · Chat"):
            with gr.Row():
                with gr.Column(scale=1, min_width=280):
                    chat_md = gr.Markdown(chat_status())
                    with gr.Row():
                        load_btn = gr.Button("Load", variant="primary")
                        unload_btn = gr.Button("Unload")
                    use = gr.Checkbox(True, label="Use the LoRA", info="Off = the original model, for comparison")
                    amount = gr.Slider(0, 1, strength(here.p), step=0.05, label="LoRA strength",
                                       info="Lower it if replies ramble or read like a document. 1 = as trained. Voice chat "
                                            "uses it too")
                    temp = gr.Slider(0, 1.5, 0.7, step=0.05, label="Temperature")
                    top_p = gr.Slider(0.05, 1, 0.8, step=0.05, label="Top-p")
                    max_new = gr.Slider(64, 1500, 500, step=20, label="Max reply tokens")
                    gr.Markdown("It imitates the author's style and can state wrong things confidently, including about them.")
                with gr.Column(scale=3):
                    bot = gr.Chatbot(label="Chat", height=520)
                    with gr.Row():
                        msg = gr.Textbox(placeholder="Type a message and press Enter", show_label=False, scale=8)
                        halt = gr.Button("Stop", scale=0, min_width=90)
                        clear = gr.Button("New chat", scale=0, min_width=110)

        with gr.Tab("7 · Voice"):
            gr.Markdown("Talk to the trained LoRA out loud, in a voice and with a face you choose.")
            gr.Button("🎙 Open voice chat", variant="primary", size="lg", link="/voice", link_target="_blank", elem_id="ls-voice")
            with gr.Row():
                with gr.Column():
                    key_md = gr.Markdown(voice.key_note())
                    gr.Markdown("Speaking uses [ElevenLabs](https://elevenlabs.io/app/settings/api-keys) with **your own key**, "
                                "and each reply uses your credits. The replies' text is sent there to be spoken. The key is "
                                "saved in your user folder, not in the project.")
                    v_key = gr.Textbox(label="ElevenLabs key", type="password")
                    with gr.Row():
                        key_btn = gr.Button("Save key")
                        forget_btn = gr.Button("Forget key")
                    v_listen = gr.Radio(voice.LISTEN, value="local", label="Listening",
                                        info="How your speech becomes text. ElevenLabs is sent your recordings")
                with gr.Column():
                    v_name = gr.Textbox(label="Name to show")
                    v_id = gr.Textbox(label="ElevenLabs voice ID", info="Your key's account must have this voice. Only use a "
                                                                        "voice and pictures you have permission to use")
                    v_model = gr.Dropdown(voice.SPEAK_MODELS, value=voice.SPEAK_MODELS[0], label="Voice model",
                                          allow_custom_value=True)
            with gr.Row():
                v_faces = [gr.Image(label=f"{label} face", type="filepath", sources=["upload"], height=220)
                           for label in voice.FACES.values()]
            with gr.Row():
                voice_btn = gr.Button("Save voice settings", variant="primary")
                try_btn = gr.Button("Save and hear a sample")
            voice_md = gr.Markdown()
            sample = gr.Audio(label="Sample", autoplay=True, interactive=False)

        with gr.Tab("8 · Export"):
            gr.Markdown("Merges the LoRA into its model and puts one GGUF file in opStudio's models folder. An 8B model needs "
                        "about 45 GB free while it works, and 24 GB of RAM or more helps.\n\nIn opStudio, refresh the "
                        "model list, load it, and **clear the System prompt box**: the LoRA was trained without one.")
            ops = gr.Textbox(guess_opstudio(), label="opStudio folder")
            with gr.Row():
                name = gr.Textbox(here.p.name, label="Model name")
                quant = gr.Dropdown(QUANTS, value="Q5_K_M", label="Size", info="Smaller number = smaller file, slightly worse")
            exp_btn = gr.Button("Export to opStudio", variant="primary")

        log = gr.Textbox(label="Output", lines=12, max_lines=12, elem_id="ls-log", autoscroll=True, interactive=False)

        def tick(drawn):
            try:
                st = here.p.metrics.stat()
                stamp = (here.p.name, st.st_mtime_ns, st.st_size)
            except OSError:
                stamp = (here.p.name, 0, 0)
            chart = gr.skip() if stamp == drawn else curve()        # redrawing makes it flicker
            return jobs.status(), "\n".join(jobs.lines), gpu(), chart, stamp, (jobs.name, jobs.state), chat_status()

        results = [model_md, base_md, use_cg, shared_cg, docs_df, docs_md, df, data_md, chats_df, chats_md, cmp_md, chat_md]

        def refresh():
            return model_card(), f"**Model:** {project_base(here.p)}", use_list(), shared_list(), doc_table(), doc_summary(), table(), data_summary(), chat_table(), chat_summary(), comparison(), chat_status()

        def finished(now, last):
            """Refresh results once, when a job ends."""
            if now == last or now[1] == "running":
                return (now, *[gr.skip()] * len(results))
            return (now, *refresh())

        now, last = gr.State(("", "idle")), gr.State(("", "idle"))
        drawn = gr.State(None)
        gr.Timer(2).tick(tick, drawn, [status_md, log, gpu_md, plot, drawn, now, chat_md], show_progress="hidden").then(
            finished, [now, last], [last, *results], show_progress="hidden")

        spoken = [v_name, v_id, v_model, v_listen, *v_faces]
        whole = [amount, proj_dd, folder, money, ask_box, name, plot, voice_md, sample, *spoken, *results]

        def everything():
            d = doc_state()
            return (strength(here.p), gr.Dropdown(projects(), value=here.p.name or None), d["folder"], d["skip_money"], asks(), here.p.name,
                    curve(), "", None, *voice_state(), *refresh())

        def switch(n):
            if n and n != here.p.name:
                if jobs.busy:
                    gr.Warning(f"{jobs.name} is running. Stop it before changing projects.")
                else:
                    chat.unload()
                    jobs.name, jobs.state = "", "idle"
                    jobs.lines.clear()
                    here.open(n)
            return everything()

        def create(text):
            idle()
            try:
                n = project_name(text)
            except ValueError as e:
                raise gr.Error(str(e))
            if n.lower() in (x.lower() for x in projects()):
                raise gr.Error(f"There's already a project called {n}.")
            return ("", [], *switch(n))

        def ask_remove():
            idle()
            n = here.p.name
            if not n:
                raise gr.Error("There's no project to remove.")
            has = "its trained LoRA, " if trained() else ""
            return n, gr.Group(visible=True), (
                f"**Remove {n}?** It leaves this list with {has}its questions, voice and other settings. Your original "
                f"documents aren't touched. The project is moved to `{REMOVED}`, so you can move it back later, or "
                "delete it there to free the space.")

        def remove(n):
            to = remove_project(n)
            gr.Info(f"Removed {n}. It's in {to}")
            return (gr.Group(visible=False), [], *everything())

        def browse(path):
            try:
                return pick_folder(path or "") or gr.skip()
            except RuntimeError as e:
                raise gr.Error(str(e))

        def scan(path):
            path = path.strip().strip('"')
            if not path:
                raise gr.Error("Choose a folder first.")
            jobs.start("Scan", HERE / "documents.py", "scan", "--folder", path)

        def build_passages(use, shared, d, m):
            idle()
            if not doc_state()["files"]:
                raise gr.Error("Scan a folder first.")
            save_docs(use, shared, d, m)
            jobs.start("Build", HERE / "documents.py", "build")

        def compare(text):
            idle()
            if not trained():
                raise gr.Error("No trained LoRA yet. Train one on the Train tab.")
            here.p.ask.write_text(text.strip() + "\n" if text.strip() else "", encoding="utf-8")
            jobs.start("Comparison", HERE / "compare.py", *CPU)

        def train(e, l, r, m, more, *smoke):
            if not chat_rows():
                raise gr.Error("Write the questions first, on the Questions tab.")
            if more and not trained():
                raise gr.Error("This project has no LoRA to continue from yet. Untick Continue from the current LoRA.")
            jobs.start("Memory test" if smoke else "Training", HERE / "train.py", "--epochs", int(e),
                       "--lr", l, "--rank", int(r), "--max-len", int(m),
                       *(["--resume"] if more else []), *smoke, *CPU)

        def export(folder, n, q):
            idle()
            remember(opstudio=folder)
            jobs.start("Export", HERE / "export.py", "--opstudio", folder, "--name", n, "--quant", q)

        knobs = [epochs, lr, rank, max_len, resume]
        q_btn.click(lambda: jobs.start("Writing questions", HERE / "make_questions.py", *CPU))
        gr.on([find.submit, find_btn.click], find_models, [find, trusted],
              [found_state, cant_md, list_md, list_html, pick, card_html])
        trusted.input(show_models, [found_state, trusted], [list_md, list_html, pick, card_html])
        clicked.change(pick_model, [clicked, found_state], [pick, card_html], show_progress="hidden")
        use_btn.click(use_model, pick, model_md).then(lambda: f"**Model:** {project_base(here.p)}", None, base_md)
        in_btn.click(sign_in, key, [key, acct_md], api_visibility="private")
        out_btn.click(sign_out, None, acct_md)
        smoke_btn.click(lambda *k: train(*k, "--smoke"), knobs)
        train_btn.click(lambda *k: train(*k), knobs)
        cmp_btn.click(compare, ask_box)
        browse_btn.click(browse, folder, folder, show_progress="hidden")
        scan_btn.click(scan, folder)
        build_btn.click(build_passages, [use_cg, shared_cg, docs_df, money])
        proj_dd.input(lambda n: ([], *switch(n)), proj_dd, [bot, *whole])
        new_btn.click(create, new_name, [new_name, bot, *whole])
        rm_btn.click(ask_remove, None, [doomed, rm_box, rm_md])
        rm_yes.click(remove, doomed, [rm_box, bot, *whole])
        gr.on([rm_no.click, proj_dd.input, new_btn.click], lambda: gr.Group(visible=False), None, rm_box, show_progress="hidden")
        key_btn.click(save_key, v_key, [v_key, key_md], api_visibility="private")
        forget_btn.click(lambda: (voice.forget_key(), voice.key_note())[1], None, key_md, api_visibility="private")
        voice_btn.click(save_voice, spoken, voice_md)
        try_btn.click(try_voice, spoken, sample)
        exp_btn.click(export, [ops, name, quant])
        stop_btn.click(jobs.stop)
        reload_btn.click(lambda: (table(), data_summary()), None, [df, data_md])
        save_btn.click(save_questions, df, data_md)
        chats_btn.click(lambda: jobs.start("Writing chat examples", HERE / "make_chats.py", *CPU))
        chats_reload.click(lambda: (chat_table(), chat_summary()), None, [chats_df, chats_md])
        chats_save.click(save_chats, chats_df, chats_md)
        own_btn.click(add_own, [own_q, own_a], [own_q, own_a, data_md])

        def load():
            yield "🟡 Loading… the first time takes a minute or more"
            try:
                chat.load()
            finally:
                yield chat_status()

        def save_strength(v):
            if here.p.name:
                here.p.chat.write_text(json.dumps({"strength": v}), encoding="utf-8")

        def respond(text, history, lora, t, p, n):
            if not text.strip():
                yield gr.skip(), gr.skip()
                return
            if not chat.loaded:
                raise gr.Error("Load the model first.")
            history = history + [{"role": "user", "content": text}]
            sent = [{"role": m["role"], "content": plain(m["content"])} for m in history]
            yield "", history
            for so_far in chat.ask(sent, lora=lora, temperature=t, top_p=p, max_new=int(n)):
                yield "", history + [{"role": "assistant", "content": so_far}]

        load_btn.click(load, None, chat_md)
        unload_btn.click(lambda: (chat.unload(), chat_status())[1], None, chat_md)
        msg.submit(respond, [msg, bot, use, temp, top_p, max_new], [msg, bot], concurrency_limit=1)
        halt.click(lambda: chat.loaded and chat.send({"stop": True}), None, None)
        clear.click(lambda: [], None, bot)
        amount.input(save_strength, amount, None, show_progress="hidden")

        def quit_app():
            jobs.stop()
            chat.unload()
            threading.Timer(1, lambda: os._exit(0)).start()
            return "**LoRA Studio has stopped.** You can close this tab."
        quit_btn.click(quit_app, None, gpu_md)
        demo.load(everything, None, whole)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7871)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--demo", action="store_true", help="sample replies in Chat and Voice, no trained LoRA needed")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}/?__theme=dark"
    names, saved = projects(), settings().get("project")
    if names:
        here.open(saved if saved in names else names[0])
    try:
        demo = build()
        server, _, _ = demo.queue().launch(server_name="127.0.0.1", server_port=a.port, css=CSS, js=DARK_JS,
                                           favicon_path=ICONS / "icon.png",
                                           prevent_thread_lock=True)
        voice.add_routes(server, here, chat)
        print("LoRA Studio:", url, flush=True)
        if not a.no_browser:
            webbrowser.open(url)
        demo.block_thread()
    except OSError as e:
        if "port" not in str(e):
            raise
        raise SystemExit(f"Port {a.port} is in use. LoRA Studio may already be running at {url}\n"
                         "Quit it first, or add --port 7872.")
    finally:
        jobs.stop()
        chat.unload()


if __name__ == "__main__":
    main()
