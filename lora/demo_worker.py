"""Stands in for chat_worker.py with --demo: sample replies, so the page can be tried without a model."""
import json, queue, sys, threading, time

REPLIES = ["This is a sample reply, because LoRA Studio is running in demo mode. With a trained LoRA, the answer would come "
           "from it instead. For now, you can see how the conversation flows, and how the face changes.",
           "Here is another sample reply. It doesn't depend on what you asked. Try interrupting me while I'm talking, or "
           "type a message instead of saying it.",
           "I'm sorry, I can't answer that. This sample shows the face used when there is no good answer."]


def main():
    stop, todo = threading.Event(), queue.Queue()

    def listen():
        for line in sys.stdin:
            d = json.loads(line)
            stop.set() if d.get("stop") else todo.put(d)
        todo.put(None)
    threading.Thread(target=listen, daemon=True).start()
    say = lambda **d: print("@@" + json.dumps(d), flush=True)
    say(ready=True)
    while (d := todo.get()) is not None:
        stop.clear()
        asked = sum(m["role"] == "user" for m in d["messages"])
        time.sleep(0.6)
        for word in REPLIES[(asked - 1) % len(REPLIES)].split(" "):
            if stop.is_set():
                break
            say(text=word + " ")
            time.sleep(0.05)
        say(done=True, error="")


if __name__ == "__main__":
    main()
