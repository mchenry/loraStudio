"""Merge the LoRA into its base model, convert to GGUF, quantize, and put it in opStudio's models folder.

    python lora/export.py --project NAME --opstudio D:\\opStudio
"""
import argparse, os, shutil, subprocess, sys, zipfile
from pathlib import Path
import httpx
from models import project_model, size
from common import P, ROOT, need_project, project_name

TOOLS = ROOT / "tools"
QUANTS = ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]


def run(*cmd):
    print(">", " ".join(str(c) for c in cmd), flush=True)
    if subprocess.run([str(c) for c in cmd]).returncode:
        raise SystemExit("That step failed; see the messages above.")


def converter(tag):
    """llama.cpp's converter, the same release as opStudio's engine, with its own packages."""
    src = TOOLS / f"llama.cpp-{tag}"
    if not (src / "convert_hf_to_gguf.py").exists():
        print(f"Downloading llama.cpp's converter ({tag})...", flush=True)
        TOOLS.mkdir(exist_ok=True)
        ref = "heads/master" if tag == "master" else f"tags/{tag}"
        z = TOOLS / "llama.cpp.zip"
        with httpx.stream("GET", f"https://github.com/ggml-org/llama.cpp/archive/refs/{ref}.zip",
                          follow_redirects=True, timeout=60) as r, open(z, "wb") as f:
            r.raise_for_status()
            for block in r.iter_bytes():
                f.write(block)
        with zipfile.ZipFile(z) as f:
            f.extractall(TOOLS)
        z.unlink()
    env = TOOLS / "convert-env"
    py = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not (env / "ready").exists():
        print("Installing the converter's packages (first time only)...", flush=True)
        run(sys.executable, "-m", "venv", env)
        run(py, "-m", "pip", "install", "-q", "-r", src / "requirements" / "requirements-convert_hf_to_gguf.txt")
        (env / "ready").touch()
    return py, src / "convert_hf_to_gguf.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opstudio", required=True, help="opStudio's folder")
    ap.add_argument("--quant", default="Q5_K_M", choices=QUANTS)
    ap.add_argument("--name", default=P.name, help="default: the project's name")
    a = ap.parse_args()
    need_project()
    ops = Path(a.opstudio)
    try:
        name = project_name(a.name)
    except ValueError as e:
        raise SystemExit(f"Model name: {e}")
    engine = ops / "bin" / "llama.cpp"
    exe = "llama-quantize.exe" if os.name == "nt" else "llama-quantize"
    quantize = next(iter(sorted(engine.rglob(exe))), None)
    # Check everything first: the merge takes a while.
    if not (P.adapter / "adapter_config.json").exists():
        raise SystemExit("No trained LoRA yet. Train one first.")
    if not quantize:
        raise SystemExit(f"Can't find {exe} under {engine}. Is that opStudio's folder, and has its setup been run?")
    params = project_model(P)["params"]
    room = params * 5 + 4e9                             # two 16-bit copies, the result, and the converter
    if shutil.disk_usage(ROOT).free < room:
        raise SystemExit(f"Exporting a {size(params)} model needs about {room / 1e9:.0f} GB free on this drive while it works.")
    version = engine / "VERSION"
    tag = version.read_text().strip() if version.exists() else ""
    py, script = converter(tag if tag.startswith("b") and tag[1:].isdigit() else "master")
    out = P.out
    full, target = out / "full.gguf", ops / "models" / name / f"{name}-{a.quant}.gguf"
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    try:
        run(sys.executable, ROOT / "lora" / "merge.py", "--project", P.name)
        run(py, script, out / "merged", "--outfile", full, "--outtype", "bf16")
        run(quantize, full, part, a.quant)
        os.replace(part, target)
    finally:                                            # the big in-between files
        shutil.rmtree(out / "merged", ignore_errors=True)
        full.unlink(missing_ok=True)
        part.unlink(missing_ok=True)
    print(f"Done: {target}\nIn opStudio: refresh the model list, load {name}, and clear the System prompt box.")


if __name__ == "__main__":
    main()
