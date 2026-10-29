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

## Opal Recall

Opal's own memory search model: BGE small (33M parameters, MIT licence) fine-tuned to find the right saved memory,
earlier message or book passage for what the user says, and to find nothing for small talk. It runs on the iPhone in
the app's memory search and picks which parts of a shared book Opal is shown.

The "Train Opal Recall" workflow runs `kaggle/recall_kernel.py` on Kaggle's free T4 GPUs:

1. Qwen3 14B writes the questions (`recall_data.py`): about passages from public-domain Project Gutenberg novels,
   invented memories, and messages from Opal-1's practice conversations. No real chats, and nothing from Gemini,
   Claude or GPT. The questions are saved to the `opal-data` branch, so later runs can reuse them.
2. BGE small is trained on them, then scored on four books and a tenth of the memories it never saw, next to the
   MiniLM model the app used before. The log prints both.
3. It's converted to 8-bit ONNX for the phone, with `opal_recall.json` holding the cut-off score the app uses for
   "nothing relevant", and uploaded to the public Hugging Face repo `Chawtin01/Opal-Recall` only if it beats MiniLM.

The app checks for that repo when it opens memory search. Until it exists, or if it won't load, MiniLM carries on.
A new model re-indexes the chats and files in the background.
