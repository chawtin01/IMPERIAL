# Opal-1

Opal's own brain: a small open model (Qwen3 1.7B) fine-tuned to be Opal, small enough to run on the iPhone.

1. **Practice conversations.** `generate.py` has a big free model write conversations in Opal's character
   (from `persona.js`) across the situations in `scenarios.py`, and keeps only the ones that pass its checks.
   The "Opal-1 practice conversations" workflow runs it daily and saves the data to the `opal-data` branch.
2. **Training** on a free Kaggle GPU (notebook to come).
3. **Building** the trained brain for the phone with the "Build brain" workflow, which uploads it to Hugging Face.

Opal-1 is trained with the short prompt in `compact_prompt.py`, because the phone only has room for about
2,000 tokens. Her character comes from the training data instead.

The "Opal-1 conversations on Kaggle" workflow is the main way to write the data: it runs
`kaggle/generate_kernel.py` on Kaggle's free T4 GPUs with Qwen3 32B, with no daily limit. It needs the
KAGGLE_USERNAME and KAGGLE_KEY secrets. The Groq workflow is a small backup, since Groq's allowance is shared with Opal.

**Training:** the "Train Opal-1" workflow runs `kaggle/train_kernel.py` (LoRA rank 32 on Qwen3 1.7B, 2 epochs, plain
ChatML so it matches the phone's runtime), prints spot-check replies in the log, merges the LoRA and uploads the model
to a private Hugging Face repo. The real chats are only used if the private Kaggle dataset `opal-1-private` exists
and "real_chats" is ticked.

## Opal's own voice

Opal speaks with Kokoro, the open voice model (Apache 2.0) that runs on the iPhone. Her voice is a Kokoro voice made
just for her, in `voices/` (a 510 x 256 grid of numbers, about 0.5 MB). The app loads it in place of Kokoro's own voices.

The "Tune Opal's voice" workflow runs `kaggle/voice_kernel.py` on a free Kaggle T4. It searches voices near hers and keeps
changes that score better on naturalness (UTMOS), clarity (Whisper's misheard words) and still sounding like her
(Resemblyzer), then checks the result on lines it never practised on. It saves `before.wav`, `after.wav` and
`opal-tuned.bin` on the run. To ship a tuned voice, add it to `voices/` under a new name (`bf_opal2.bin`) and change
`OPAL_VOICE` in `app.js`, so phones fetch the new one instead of their saved copy.
