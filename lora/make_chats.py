"""Write chat examples, so the LoRA learns to talk and not only to write documents.

The base model turns each passage that has a question into a short spoken reply, using only what the passage
says. A little small talk is added too. Everything can be edited on the Questions tab, and what's already
there is kept. A blank reply is left out of training. Training puts them together in common.training_rows.
"""
import argparse, re
from common import P, generate, load_base, need_project, passage_key, project_base, read, talk, write_rows

REPLY = """Below are a passage by an author and a question a colleague asked them. Write what the author would say back, out loud, in conversation.

- One to three short sentences, at most 60 words.
- Speak as the author, in the first person. If the passage describes a group's work, say "we".
- Be natural, plain and direct. Keep the author's own words and opinions where they sound like speech.
- Use only what the passage says. Add no facts, names or numbers.
- Don't mention a passage, text, paper or proposal.

Question: {}

Passage: {}

Reply with the spoken answer only."""

SMALL_TALK = [
    ("Hi", "Hi! What's on your mind?"),
    ("Hello", "Hello! Good to hear from you."),
    ("Hey, how's it going?", "Going well, thanks. How about you?"),
    ("Good morning", "Good morning! What are we talking about today?"),
    ("How are you?", "I'm good, thanks for asking. How are you doing?"),
    ("What's up?", "Not much. What's up with you?"),
    ("Nice to meet you", "Nice to meet you too."),
    ("Do you have a minute?", "Sure. What do you need?"),
    ("Can I ask you something?", "Of course, go ahead."),
    ("Can you help me with something?", "Happy to try. What is it?"),
    ("Thanks!", "You're welcome."),
    ("Thank you, that was really helpful", "Glad it helped."),
    ("Sorry to bother you", "No bother at all."),
    ("I'm not sure I agree with that", "Fair enough. What do you see differently?"),
    ("I don't follow. Can you put it more simply?", "Sure. Which part lost you?"),
    ("That's interesting", "I think so too. Anything you want to dig into?"),
    ("OK", "OK. Anything else?"),
    ("Never mind", "No problem."),
    ("Talk to you later", "Sounds good. Talk soon."),
    ("Goodbye", "Bye! Take care."),
    ("Are you an AI?", "Yes. I'm an AI trained on one person's writing. I'm not the person, and I can get things wrong."),
    ("Am I talking to a real person?", "No, I'm an AI that imitates how one person writes. Check anything important with them."),
    ("What did you do last weekend?", "I can't tell you that. I'm an AI trained on someone's writing, so I don't have weekends."),
    ("What's in the news today?", "I don't know. I can't look things up, so a news site is a better bet."),
]
ABOUT = ["Can you tell me about yourself?", "What do you do?", "What are you working on these days?",
         "How did you get into your field?", "What do you care most about in your work?", "What do you do outside of work?"]


def clean(text):
    """The reply as one tidy paragraph, or "" if it can't be used."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^\W*(the author|author|assistant|reply|answer|spoken answer|a)\W*:[\s*]*", "", text, flags=re.I).strip()
    if len(text) > 1 and text[0] in '"“' and text[-1] in '"”':
        text = text[1:-1].strip()
    if re.search(r"\b(the|this) (passage|author)\b|\bas an ai\b", text, re.I):
        return ""
    return text if text.endswith((".", "!", "?")) and 4 <= len(text.split()) <= 90 else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=project_base())
    ap.add_argument("--no-4bit", action="store_true", help="for testing without a GPU")
    a = ap.parse_args()
    need_project()
    asked = []
    for split in ("train", "valid"):
        f = P.data / f"chat_{split}.jsonl"
        asked += [r for r in (read(f) if f.exists() else []) if r["kind"] == "question"]
    if not asked:
        raise SystemExit("Write the questions first, at the top of the Questions tab.")
    have = talk()
    for user in ABOUT:                                      # only the author can answer these, so they start blank
        have.setdefault(f"about:{user}", {"kind": "about you", "source": "", "user": user, "answer": ""})
    for user, answer in SMALL_TALK:
        have.setdefault(f"talk:{user}", {"kind": "small talk", "source": "", "user": user, "answer": answer})
    save = lambda: write_rows(P.talk, [{**r, "key": k} for k, r in have.items()])
    save()
    todo = list({k: r for r in asked if (k := passage_key(r["answer"])) not in have}.items())
    made = 0
    if todo:
        model, tok = load_base(a.base, not a.no_4bit)
    for i, (key, r) in enumerate(todo, 1):
        ask = REPLY.format(r["user"], r["answer"])
        reply = clean(generate(model, tok, ask, 130, sample=False)) or clean(generate(model, tok, ask, 130))
        if reply:
            have[key] = {"kind": "reply", "source": r["source"], "user": r["user"], "answer": reply}
            made += 1
        if i % 10 == 0 or i == len(todo):
            save()                                          # so stopping keeps what's done
            print(f"{i}/{len(todo)}", flush=True)
    print(f"{made} replies written, {len(todo) - made} passages without a usable one. Now read them on the Questions tab, "
          "and answer the ones about you.")


if __name__ == "__main__":
    main()
