# Opal-1

Opal's own brain: a small open model (Qwen3 1.7B) fine-tuned to be Opal, small enough to run on the iPhone.

1. **Practice conversations.** `generate.py` has a big free model write conversations in Opal's character
   (from `persona.js`) across the situations in `scenarios.py`, and keeps only the ones that pass its checks.
   The "Opal-1 practice conversations" workflow runs it daily and saves the data to the `opal-data` branch.
2. **Training** on a free Kaggle GPU (notebook to come).
3. **Building** the trained brain for the phone with the "Build brain" workflow, which uploads it to Hugging Face.

Opal-1 is trained with the short prompt in `compact_prompt.py`, because the phone only has room for about
2,000 tokens. Her character comes from the training data instead.
