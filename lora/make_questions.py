"""Make the training data conversational.

The base model reads each passage and writes the question it would answer, so training pairs
become "question -> the author's own words". Only the questions are machine-written.
Passages that already have a question keep it, with any edits.
"""
import argparse, re
from common import P, generate, load_base, need_project, project_base, read, write_rows

ASK = """Below is a passage by an author. Write the one question a colleague might ask in conversation that this passage answers well. Address the author as "you". Don't mention a passage, text, paper or proposal. At most 25 words. Reply with the question only.

{}"""


def unlabel(q):
    """Without a label the model sometimes adds, such as "Assistant:"."""
    return re.sub(r"^\W*(assistant|user|colleague|question|q)\W*:\W*", "", q, flags=re.I)


def clean(q):
    q = unlabel(q).strip().splitlines()[0].strip().strip('"“”').strip() if q.strip() else ""
    return q if q.endswith("?") and 4 <= len(q.split()) <= 45 else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=project_base())
    ap.add_argument("--no-4bit", action="store_true", help="for testing without a GPU")
    a = ap.parse_args()
    need_project()
    if not (P.data / "train.jsonl").exists():
        raise SystemExit("Build the passages first, on the Documents tab.")
    have, model, tok = {}, None, None
    for split in ("train", "valid"):
        f = P.data / f"chat_{split}.jsonl"
        have |= {r["answer"]: r["user"] for r in (read(f) if f.exists() else []) if r["kind"] == "question"}
    done = {}
    for split in ("train", "valid"):
        rows, made, kept = read(P.data / f"{split}.jsonl"), 0, 0
        todo = [r for r in rows if r["kind"] == "draft"]
        for i, r in enumerate(todo, 1):
            q = unlabel(have.get(r["answer"], ""))
            kept += bool(q)
            if not q:
                if model is None:
                    model, tok = load_base(a.base, not a.no_4bit)
                q = clean(generate(model, tok, ASK.format(r["answer"]), 60, sample=False))
                made += bool(q)
            if q:
                r.update(user=q, kind="question")
            if i % 25 == 0 or i == len(todo):
                print(f"{split}: {i}/{len(todo)}", flush=True)
        done[split] = rows
        print(f"{split}: {made} questions written, {kept} kept, {len(todo) - made - kept} left as writing prompts")
    for split, rows in done.items():
        write_rows(P.data / f"chat_{split}.jsonl", rows)


if __name__ == "__main__":
    main()
