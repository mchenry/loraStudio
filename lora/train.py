"""Train the LoRA (QLoRA: the base model stays frozen in 4-bit). Saves out/adapter in the project.

    python lora/train.py --project NAME --smoke     a few steps on the longest examples: does it fit in memory?
    python lora/train.py --project NAME             the real run
"""
import argparse, json, math, random, time
from common import P, load_base, need_project, project_base, prompt_text, read, reply_format


def encode(tok, row, max_len, form):
    """Token ids and where the answer starts. Only the answer is learned from."""
    p = tok(prompt_text(tok, row["user"]), add_special_tokens=False)["input_ids"]
    a = tok(form[0] + row["answer"] + form[1], add_special_tokens=False)["input_ids"]
    if len(a) > max_len - 32:               # cut long: no end mark, so it doesn't learn to stop midway
        a = a[:max_len - 32]
    room = max_len - len(a)
    if len(p) > room:                       # keep the prompt's opening tokens and its end
        p = p[:8] + p[-(room - 8):]
    return {"ids": p + a, "start": len(p), "who": row["authorship"]}


def epoch_rows(rows, epoch, rng):
    """All solo examples, plus a fresh, equally long slice of the co-authored ones."""
    solo = [r for r in rows if r["who"] == "solo"]
    shared = [r for r in rows if r["who"] != "solo"]
    size = lambda rs: sum(len(r["ids"]) - r["start"] for r in rs)
    budget, start, take = size(solo) or size(shared), 0, []
    order = shared[:]
    random.Random(7).shuffle(order)
    if order:
        per = max(1, round(len(order) * min(1, budget / size(order))))
        start = epoch * per
        take = [order[(start + i) % len(order)] for i in range(min(per, len(order)))]
    out = solo + take
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=project_base(), help="default: the project's model")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1024, help="lower to 768 or 640 if memory runs out")
    ap.add_argument("--accum", type=int, default=4, help="examples per update")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-4bit", action="store_true", help="for testing without a GPU")
    a = ap.parse_args()
    need_project()
    import torch
    from peft import LoraConfig, get_peft_model
    chat, draft = P.data / "chat_train.jsonl", P.data / "train.jsonl"
    if not chat.exists():
        raise SystemExit("Write the questions first (lora/make_questions.py).")
    if {r["answer"] for r in read(chat)} != {r["answer"] for r in read(draft)}:
        raise SystemExit("The documents have changed since the questions were written. Press Write questions again.")
    torch.manual_seed(7)
    rng = random.Random(7)
    model, tok = load_base(a.base, not a.no_4bit)
    dev = model.device
    model.config.use_cache = False
    # Not peft's prepare_model_for_kbit_training: it turns the embeddings to 32-bit, too big for 10 GB.
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=a.rank * 2, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules="all-linear"))              # every layer except the output head
    model.print_trainable_parameters()
    form = reply_format(tok)
    rows = [encode(tok, r, a.max_len, form) for r in read(chat) + (read(P.own) if P.own.exists() else [])]
    valid = [encode(tok, r, a.max_len, form) for r in read(P.data / "chat_valid.jsonl")]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    plan = [epoch_rows(rows, e, rng) for e in range(a.epochs)]
    if a.smoke:
        plan, valid = [sorted(rows, key=lambda r: -len(r["ids"]))[:4 * a.accum]], valid[:2]
    total = sum(math.ceil(len(p) / a.accum) for p in plan)
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) *
                                              (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))

    def loss_of(r):
        ids = torch.tensor([r["ids"]], device=dev)
        keep = torch.arange(r["start"] - 1, ids.shape[1] - 1, device=dev)    # logits for the answer only
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            logits = model(input_ids=ids, logits_to_keep=keep).logits[0]
        return torch.nn.functional.cross_entropy(logits.float(), ids[0, r["start"]:])

    def check():
        model.eval()
        by = {}
        with torch.no_grad():
            for r in valid:
                by.setdefault(r["who"], []).append(loss_of(r).item())
        model.train()
        return {k: sum(v) / len(v) for k, v in by.items()}

    show = lambda d: ", ".join(f"{k} {v:.3f}" for k, v in d.items())
    P.out.mkdir(parents=True, exist_ok=True)
    if not a.smoke:
        P.metrics.write_text("")

    def record(step, values):
        if not a.smoke:
            with open(P.metrics, "a") as f:
                f.writelines(json.dumps({"step": step, "loss": v, "kind": k}) + "\n" for k, v in values.items())

    first = check()
    record(0, {f"held-out {k}": v for k, v in first.items()})
    print("held-out loss before training:", show(first), flush=True)
    model.train()
    step, best, t0 = 0, float("inf"), time.time()
    for e, todo in enumerate(plan, 1):
        for i in range(0, len(todo), a.accum):
            group, tot = todo[i:i + a.accum], 0
            for r in group:
                loss = loss_of(r) / len(group)
                loss.backward()
                tot += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            record(step, {"training": tot})
            if step % 5 == 0 or a.smoke:
                left = (time.time() - t0) / step * (total - step) / 60
                print(f"step {step}/{total}  loss {tot:.3f}  about {left:.0f} min left", flush=True)
        held = check()
        record(step, {f"held-out {k}": v for k, v in held.items()})
        score = held.get("solo", next(iter(held.values())))
        note = ""
        if not a.smoke and score < best:
            best, note = score, "  <- best so far, saved"
            model.save_pretrained(str(P.adapter))
            tok.save_pretrained(str(P.adapter))
        print(f"epoch {e}: held-out loss {show(held)}{note}", flush=True)
    if dev.type == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GB")
    print("Smoke test passed; nothing was saved." if a.smoke else f"Adapter saved in {P.adapter}")


if __name__ == "__main__":
    main()
