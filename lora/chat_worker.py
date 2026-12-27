"""Holds the model for the Chat tab in its own process, so Unload always frees the GPU.
Reads one JSON request per line; answers with lines starting with @@."""
import argparse, json, queue, sys, threading
from common import NO_LOOPS, P, adapter_base, load_base, prompt_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-4bit", action="store_true")
    a = ap.parse_args()
    import contextlib, torch
    from peft import PeftModel
    from peft.helpers import rescale_adapter_scale
    from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer
    say = lambda **d: print("@@" + json.dumps(d), flush=True)
    model, tok = load_base(adapter_base(), not a.no_4bit)
    model = PeftModel.from_pretrained(model, str(P.adapter)).eval()
    stop, todo = threading.Event(), queue.Queue()

    def listen():
        for line in sys.stdin:
            d = json.loads(line)
            stop.set() if d.get("stop") else todo.put(d)
        todo.put(None)
    threading.Thread(target=listen, daemon=True).start()

    class Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kw):
            return torch.full((input_ids.shape[0],), stop.is_set(), device=input_ids.device, dtype=torch.bool)

    say(ready=True)
    while (d := todo.get()) is not None:
        stop.clear()
        turns = d["messages"]
        while True:                                     # drop the oldest turns if the chat gets long
            ids = tok(prompt_text(tok, turns), return_tensors="pt", add_special_tokens=False,
                      return_token_type_ids=False)
            if ids["input_ids"].shape[1] <= 3000 or len(turns) < 3:
                break
            turns = turns[2:]
        stream = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        err, part = [], float(d.get("strength", 1)) if d["lora"] else 0.0
        blend = contextlib.nullcontext() if part == 1 else rescale_adapter_scale(model, part) if part else model.disable_adapter()

        def run():
            try:
                with torch.no_grad(), blend:
                    model.generate(**ids.to(model.device), streamer=stream, max_new_tokens=d["max_new"],
                                   do_sample=d["temperature"] > 0, temperature=d["temperature"] or 1.0,
                                   top_p=d["top_p"], top_k=20, **NO_LOOPS, pad_token_id=tok.pad_token_id,
                                   stopping_criteria=StoppingCriteriaList([Stop()]))
            except Exception as e:
                err.append(str(e))
                stream.end()
        t = threading.Thread(target=run)
        t.start()
        for piece in stream:
            if piece:
                say(text=piece)
        t.join()
        say(done=True, error=err[0] if err else "")


if __name__ == "__main__":
    main()
