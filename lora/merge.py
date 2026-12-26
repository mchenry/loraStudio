"""Run by export.py. Fold the LoRA into the full model, on the CPU: out/merged in the project."""
import argparse
from common import P, adapter_base, load_base, need_project


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=adapter_base())
    a = ap.parse_args()
    need_project()
    from peft import PeftModel
    model, tok = load_base(a.base, four_bit=False)
    model = PeftModel.from_pretrained(model, str(P.adapter)).merge_and_unload()
    # opStudio has no thinking switch; the LoRA was trained with thinking off, so make that the default.
    if "enable_thinking" in tok.chat_template:
        tok.chat_template = "{%- set enable_thinking = false %}" + tok.chat_template
    out = P.out / "merged"
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    print("Merged model saved in", out)


if __name__ == "__main__":
    main()
