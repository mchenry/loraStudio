"""Voice chat with the trained LoRA: the page at /voice, speech in both directions, and the settings.
Speaking uses ElevenLabs with your own key. Listening runs on this computer, or uses the same key."""
import io, json, os, queue, re, shutil, threading, wave
from pathlib import Path
import httpx

API = "https://api.elevenlabs.io/v1"
KEY_FILE = Path.home() / ".lorastudio" / "elevenlabs_key.txt"      # outside the project, so copies don't carry it
PAGE = Path(__file__).resolve().parent / "voice.html"
FACES = {"base": "Resting", "thinking": "Thinking", "info": "Answering", "sorry": "Sorry"}
SPEAK_MODELS = ["eleven_v4_turbo", "eleven_v4", "eleven_flash_v2_5", "eleven_multilingual_v2"]
LISTEN = [("On this PC (free, private; downloads about 500 MB once)", "local"), ("ElevenLabs (uses your key)", "elevenlabs")]
DEFAULTS = {"name": "", "voice_id": "", "model": SPEAK_MODELS[0], "listen": "local"}
MAX_WAV = 5_000_000


class VoiceError(Exception):
    """A problem worth showing as is."""


def settings(p):
    try:
        return DEFAULTS | json.loads((p.root / "voice.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return dict(DEFAULTS)


def save_settings(p, name, voice_id, model, listen):
    voice_id = voice_id.strip()
    if voice_id and not re.fullmatch(r"[A-Za-z0-9]{8,64}", voice_id):
        raise VoiceError("That doesn't look like a voice ID. In ElevenLabs, open the voice's menu and choose Copy voice ID.")
    d = {"name": name.strip(), "voice_id": voice_id, "model": model, "listen": listen}
    (p.root / "voice.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def face(p, state):
    f = p.root / "faces" / f"{state}.jpg"
    return f if state in FACES and f.is_file() else None


def save_face(p, state, source):
    """Keep a picture as a JPEG up to 900 pixels tall; None removes it."""
    from PIL import Image, ImageOps
    to = p.root / "faces" / f"{state}.jpg"
    if not source:
        to.unlink(missing_ok=True)
        return
    to.parent.mkdir(exist_ok=True)
    with Image.open(source) as im:
        if im.format == "JPEG" and im.height <= 900 and im.width <= 900:
            shutil.copyfile(source, to)
            return
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((900, 900))
        im.save(to, quality=90)


def key():
    k = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    try:
        return k or KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def key_note():
    if os.environ.get("ELEVENLABS_API_KEY", "").strip():
        return "🟢 Using the key that was loaded at startup. It's used instead of one saved here."
    return f"🟢 A key is saved in `{KEY_FILE}`." if key() else "⚪ No key yet. Without one, replies are shown but not spoken."


def save_key(text):
    text = text.strip()
    if not re.fullmatch(r"[\x21-\x7e]{16,200}", text):
        raise VoiceError("Paste the whole key, with no spaces.")
    KEY_FILE.parent.mkdir(mode=0o700, exist_ok=True)
    KEY_FILE.touch(mode=0o600)
    KEY_FILE.write_text(text, encoding="utf-8")


def forget_key():
    KEY_FILE.unlink(missing_ok=True)


def eleven(path, **kw):
    if not key():
        raise VoiceError("Add your ElevenLabs key on the Voice tab first.")
    try:
        r = httpx.post(API + path, headers={"xi-api-key": key()}, timeout=60, **kw)
    except httpx.HTTPError as e:
        raise VoiceError(f"Couldn't reach ElevenLabs ({type(e).__name__}).") from None
    if r.status_code == 200:
        return r
    try:
        d = r.json()["detail"]
        said = d["message"] if isinstance(d, dict) else str(d)
    except (ValueError, KeyError, TypeError):
        said = ""
    said = said.replace(key(), "…")[:300]
    if r.status_code == 401:
        raise VoiceError(f"ElevenLabs refused the key. {said}".strip())
    if r.status_code == 404:
        raise VoiceError(f"Your ElevenLabs account can't use this voice. Check the voice ID. {said}".strip())
    raise VoiceError(f"ElevenLabs error {r.status_code}. {said}".strip())


def speakable(text):
    text = re.sub(r"\s*\[\d[\d,;\s–-]*\]", "", text)               # citation marks; [words] can be read as acting cues
    return re.sub(r"[*`]+|^#+\s*", "", text, flags=re.M).strip()[:2500]


def speak(s, text):
    """MP3 bytes of the text in the project's voice."""
    if not s["voice_id"]:
        raise VoiceError("Add a voice ID on the Voice tab first.")
    text = speakable(text)
    if not text:
        return b""
    return eleven(f"/text-to-speech/{s['voice_id']}", params={"output_format": "mp3_44100_128"},
                  json={"text": text, "model_id": s["model"]}).content


class Ears:
    """Whisper on the CPU, so it doesn't take GPU memory from the model."""

    def __init__(self):
        self.model, self.lock = None, threading.Lock()

    def ready(self):
        with self.lock:
            if self.model is None:
                try:
                    from faster_whisper import WhisperModel
                    self.model = WhisperModel("small.en", device="cpu", compute_type="int8")
                except ImportError:
                    raise VoiceError("Listening on this PC needs faster-whisper. Run setup.bat again.") from None
                except Exception as e:
                    raise VoiceError(f"Couldn't load the speech recognizer: {str(e)[:200]}") from None
            return self.model

    def hear(self, wav):
        import numpy as np
        try:
            with wave.open(io.BytesIO(wav)) as w:               # the page sends 16 kHz, 16-bit, one channel
                if (w.getframerate(), w.getsampwidth(), w.getnchannels()) != (16000, 2, 1):
                    raise wave.Error
                sound = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("float32") / 32768
        except (wave.Error, EOFError):
            raise VoiceError("Couldn't read the recording.") from None
        model = self.ready()
        with self.lock:
            parts, _ = model.transcribe(sound, beam_size=1, vad_filter=True, condition_on_previous_text=False)
            return " ".join(x.text.strip() for x in parts).strip()


ears = Ears()


def transcribe(s, wav):
    if s["listen"] == "local":
        return ears.hear(wav)
    r = eleven("/speech-to-text", data={"model_id": "scribe_v3", "language_code": "en", "tag_audio_events": "false"},
               files={"file": ("speech.wav", wav, "audio/wav")})
    return r.json().get("text", "").strip()


def add_routes(app, here, chat):
    """Serve the voice page next to the main one."""
    from fastapi import Request
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
    from fastapi.routing import APIRoute
    from starlette.concurrency import run_in_threadpool

    def guard(fn):
        """Only this page may call these: they use the GPU and a paid key."""
        async def run(request: Request):
            host = request.headers.get("host", "").rsplit(":", 1)[0]
            if host not in ("127.0.0.1", "localhost") or request.headers.get("x-lora-studio") != "1":
                return JSONResponse({"error": "Open the voice page from LoRA Studio."}, 403)
            if request.headers.get("x-project") != here.p.name:
                return JSONResponse({"error": "The open project changed. Reload this page."}, 409)
            if int(request.headers.get("content-length") or 0) > MAX_WAV:
                return JSONResponse({"error": "That recording is too long."}, 413)
            body = await request.body()
            try:
                return await run_in_threadpool(fn, body)
            except Exception as e:                              # VoiceError and Gradio's errors read well as they are
                return JSONResponse({"error": str(e).strip("'\"")[:400] or type(e).__name__}, 400)
        return run

    def page():
        s = settings(here.p)
        info = {"project": here.p.name, "name": s["name"] or here.p.name, "speaks": bool(key() and s["voice_id"]),
                "faces": [f for f in FACES if face(here.p, f)]}
        text = PAGE.read_text(encoding="utf-8").replace("__INFO__", json.dumps(info).replace("<", "\\u003c"))
        return HTMLResponse(text, headers={"Cache-Control": "no-store"})

    def picture(state: str):
        f = face(here.p, state)
        return FileResponse(f, headers={"Cache-Control": "no-store"}) if f else Response(status_code=404)

    def load(_):
        if settings(here.p)["listen"] == "local":
            ears.ready()
        if not chat.loaded:
            chat.load()
        return {"ok": True}

    replying = threading.Event()

    def ask(body):
        turns = [{"role": m["role"], "content": str(m["content"])} for m in json.loads(body)["messages"]]
        if not chat.loaded:
            raise VoiceError("The model isn't loaded. Press Start again.")

        if replying.is_set():                                   # left over from a page that was closed
            chat.send({"stop": True})
        out = queue.Queue()

        def write():
            """Runs to the end even if the page goes away, so the next question isn't stuck behind it."""
            sent = 0
            try:
                for text in chat.ask(turns, lora=True, temperature=0.7, top_p=0.8, max_new=300):
                    replying.set()
                    out.put({"text": text[sent:]})
                    sent = len(text)
                out.put({"done": True})
            except Exception as e:
                out.put({"error": str(e).strip("'\"")[:400]})
            finally:
                replying.clear()
                out.put(None)
        threading.Thread(target=write, daemon=True).start()

        def lines():
            while (d := out.get()) is not None:
                yield json.dumps(d) + "\n"
        return StreamingResponse(lines(), media_type="application/x-ndjson")

    def stop(_):
        if chat.loaded:
            chat.send({"stop": True})
        return {"ok": True}

    routes = [APIRoute("/voice", page, methods=["GET"]), APIRoute("/voice/face/{state}", picture, methods=["GET"])]
    for name, fn in {"load": load, "ask": ask, "stop": stop,
                     "transcribe": lambda wav: {"text": transcribe(settings(here.p), wav)},
                     "speak": lambda body: Response(speak(settings(here.p), json.loads(body)["text"]), media_type="audio/mpeg")}.items():
        routes.append(APIRoute(f"/voice/{name}", guard(fn), methods=["POST"], response_model=None))
    app.router.routes[:0] = routes                              # before Gradio's own catch-all routes
