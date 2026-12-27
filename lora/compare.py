"""Answers from the original model and with the LoRA, side by side, in the project's out/compare.md."""
import argparse
from common import P, adapter_base, generate, load_base, need_project, read


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=adapter_base())
    ap.add_argument("--no-4bit", action="store_true", help="for testing without a GPU")
    ap.add_argument("--max-new", type=int, default=400)
    a = ap.parse_args()
    need_project()
    from peft import PeftModel
    model, tok = load_base(a.base, not a.no_4bit)
    model = PeftModel.from_pretrained(model, str(P.adapter)).eval()
    own = [q.strip() for q in P.ask.read_text(encoding="utf-8").splitlines() if q.strip()] if P.ask.exists() else []
    held = sorted(read(P.data / "chat_valid.jsonl"), key=lambda r: (r["kind"] != "question", r["authorship"] != "solo"))
    held = [r["user"] for r in held[:4 if own else 8]]
    out = []
    asks = own + held
    print(f"Asking {len(asks)} questions, each with and without the LoRA. The answers appear when all are done.", flush=True)
    for i, q in enumerate(asks, 1):
        print(f"question {i}/{len(asks)}: {q[:80]}{'…' if len(q) > 80 else ''}", flush=True)
        with model.disable_adapter():
            plain = generate(model, tok, q, a.max_new)
        out.append(f"## {q}\n\n**Original model**\n\n{plain}\n\n**With the LoRA**\n\n{generate(model, tok, q, a.max_new)}\n")
    P.compare.write_text("\n".join(out), encoding="utf-8")
    print(f"Written to {P.compare}")


if __name__ == "__main__":
    main()
