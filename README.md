# LoRA Studio: train a language model on a folder of documents

A browser page, in the style of opStudio, that reads a folder of documents, trains a LoRA on
a model you choose (Qwen3-8B unless you change it) with an RTX 3080, compares the two, lets you chat with it, and exports it
to opStudio. Each LoRA is its own project.

## Setup (Windows PC with an NVIDIA GPU, 10 GB or more)

Needs Python 3.12 (3.11 and 3.13 also work), a current NVIDIA driver, and about 30 GB free
(45 GB more while exporting).

1. Copy this folder to the PC, for example next to opStudio.
2. Unload any model in opStudio, or quit it. The two can't share the GPU.
3. Double-click `loraStudio.bat`. The first run installs PyTorch and the other packages, then
   the page opens at <http://127.0.0.1:7871>. Keep the console window open. It also makes a
   **LoRA Studio** shortcut you can copy to your Desktop.

To stop it, press **Quit LoRA Studio** on the page. If it's stuck, or `git pull` says a file is in use,
double-click `stop-loraStudio.bat`. It ends only this folder's LoRA Studio and what it started; training
stopped this way keeps only what it had already saved.

The page header shows the version that's running: the git commit, such as `version ac1ae41`, or `dev` and a
fingerprint of the code if the folder isn't a git clone. If it's still the old one after an update, restart
LoRA Studio.

## On a Mac, to try the page

```bash
./loraStudio.sh --demo
```

The first run installs what the page needs into `~/.venvs/lorastudio`. With `--demo`, Chat and Voice
give sample replies, so you can try them without a trained LoRA; leave it off for the real thing.
Both use the projects in this folder, so changes are kept. Writing questions, training, comparing
and exporting need the Windows PC.

## Keys

Keys are optional. Both launchers (`loraStudio.sh` and `loraStudio.bat`) load these files from this folder
if they exist, one key per file:

| File | Sets | Needed for |
|---|---|---|
| `elevenlabs_key.txt` | `ELEVENLABS_API_KEY` | Speaking in voice chat |
| `hf_token.txt` | `HF_TOKEN` | Models marked 🔒 |

A variable you've already set wins over the file. You can also enter either key on the page instead,
which saves it in your user folder. The files are plain text and git ignores them, but copying this
folder copies them too.

## Using it

Pick a project at the top, or type a name and press **Create**. **Remove…** takes the open
project off the list, after asking; it's moved to `projects/.removed/`, not deleted. Then go through
the tabs:

1. **Model**: search Hugging Face, pick a model and press **Use this model for the project**, or
   keep Qwen3-8B. See *Choosing a model* below.
2. **Documents**: press **Browse…** to choose a folder (or paste its path), then **Scan folder**. It reads PDF, Word (.docx),
   text and Markdown files, including subfolders, and changes none of them. Untick what it
   shouldn't learn from, tick the co-authored ones, and press **Save choices and build passages**.
3. **Questions**: press **Write questions**. The first time, this downloads the model (about
   16 GB for Qwen3-8B). It writes a question for each passage; read them, fix any that don't fit, and press
   **Save my edits**. Pressing Write questions again only fills in passages that have none.
   Add your own question-and-answer examples here too.
   Then press **Write chat examples**. Passages alone teach it to write documents, so ask it anything
   and it recites a paper. This step has the model turn each passage into a short spoken reply, and adds
   some small talk. Read them, since the wording is partly the model's; empty a reply to leave it out.
   The first few are about the author and start blank: only they can answer them. If the LoRA was
   already trained without chat examples, train it again from the start rather than continuing.
4. **Train**: press **Test that it fits**, then **Train**. If memory runs out, lower *Longest
   example* to 768 or 640 under More settings, or pick a smaller model. When the held-out line
   stops falling, more epochs won't help. To train a finished LoRA further, tick **Continue from the
   current LoRA** first: it picks up from the best epoch and is replaced only if the result scores
   better. Without it, training starts over and replaces the LoRA.
5. **Compare**: the same questions answered by the original model and with the LoRA.
6. **Chat**: talk to it; untick *Use the LoRA* to hear the original model. If replies ramble
   or read like a document, lower **LoRA strength**; voice chat uses it too. Exports and Compare always use
   the full LoRA. The LoRA can invent facts, including about the author.
7. **Voice**: talk to it out loud. See *Voice chat* below.
8. **Export**: makes one GGUF file in opStudio's `models` folder. In opStudio, refresh the model
   list, load it, and clear the **System prompt** box, because LoRAs are trained without one.

After changing the documents, build, write questions, write chat examples and train again. After changing the model, train again.

## Choosing a model

- Search, then click a row to see the model's details, and press **Use this model for the project**.
  ★ marks the biggest trusted model that should fit.
- 🛡 rates where a model comes from: ✅ its maker or a well-known copy of the original, ⚠️ reasons to
  look closer, ⛔ safety training removed or files flagged by Hugging Face's scanner. The details
  give the reasons. It says nothing about how well a model behaves. Only ✅ models are listed until
  you untick the box. The lists behind it are at the top of `lora/modelinfo.py`.
- The list also shows each model's maker, download size, license, downloads, likes, and an estimate of the GPU memory training needs:
  🟢 should fit, 🟡 tight, 🔴 too big. These are estimates, so press **Test that it fits** on the
  Train tab before a long run. On 10 GB, about 8B is the limit, even though opStudio runs larger ones.
- Works with Qwen 2.5 and 3, Llama, Mistral, Gemma 2, Gemma 3 1B, Phi-3 and Phi-4, Granite 3 and
  SmolLM3. Models that also take images (Qwen3.5, Gemma 4), mixture-of-experts models and models
  that always think aloud can't be trained here; the page says why for each one it finds.
- Models downloaded in opStudio are GGUF files, which can't be trained. The original is downloaded
  separately.
- 🔒 models, such as Meta's Llama, need a free Hugging Face account: accept the license on the
  model's page, then sign in under **Hugging Face account** with a read token.
- Check the license before sharing a LoRA or an exported model.

## Voice chat

Open **Voice**, then **Open voice chat**. Press **Start**, wait a second while it measures the room,
and talk; it answers when you pause. It doesn't listen while it speaks, so use **Stop this reply** to
interrupt. You can type too. The banner at the top shows whose turn it is: **green** with a soft chime
means talk now, blue means it's hearing you, and moving stripes mean the mic is paused while it thinks
or speaks. The voice, name and face belong to the open project.

- **Speaking** uses ElevenLabs with your own key. Use `elevenlabs_key.txt` (see *Keys*), or
  paste it on the Voice tab, which saves it as plain text in `.lorastudio` in your user folder. If the key is restricted, it needs text to speech
  (and speech to text, if you choose ElevenLabs for listening). Every reply uses credits.
- The **voice ID** must be one your ElevenLabs account can use. Without a key or a voice ID, replies
  are shown but not spoken.
- **Listening** needs no key: Whisper runs on the PC's processor, leaving the GPU to the model. It
  downloads about 500 MB the first time and understands English only.
- **Faces** are up to four pictures, shown while it rests, thinks, answers or can't answer.
- Only use a voice and pictures you have permission to use, and tell people they're hearing an AI.

## What leaves the PC

The page is only reachable from that computer. Your documents are never uploaded. It goes online to
search Hugging Face and to download packages, models and llama.cpp's converter. If you use a voice,
the text of each spoken reply goes to ElevenLabs, and a LoRA can repeat passages it was trained on.
If you choose ElevenLabs for listening, your recordings go there too.

## What makes a good folder

- One person's writing, in English prose. 5,000 words teaches some style; more is better.
- Nothing private. A LoRA can repeat its training text word for word. Passages with email
  addresses, phone numbers or US Social Security numbers are left out, but names, addresses and
  other private details are not detected.
- Scanned PDFs have no text to read, and old `.doc` files aren't supported; save them as `.docx`.
- At most 1,000 documents per folder.

A LoRA picks up style better than facts. It can state wrong things confidently, including about
the author.

## How passages are chosen

Documents are cut into passages of about 90 to 330 words. References, headers, garbled text and
near-copies (such as two drafts) are dropped. Each epoch uses all of the author's solo passages
and only an equal amount of co-authored text. Some passages are held out to measure progress.

## Files

| Path | What it is |
|---|---|
| `projects/<name>/model.json` | The chosen model |
| `projects/<name>/documents.json` | The folder and your choices |
| `projects/<name>/data/` | Passages, questions and your own examples |
| `projects/<name>/voice.json`, `faces/` | Voice ID and settings, and pictures |
| `projects/.removed/` | Projects you removed. Move one back into `projects/` to restore it, or delete it to free the space |
| `projects/<name>/out/` | The trained LoRA, loss numbers and comparison |
| `logs/<name>/` | Output of each step |
| `assets/` | The icon |
| `lora/` | The code; every script also runs alone with `--project NAME` |

## The KGMQwen3 project

The first project, kept only on the author's computers. Its passages are already built, so choose a
model or keep Qwen3-8B, then start at **Questions**.
