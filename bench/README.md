# Opal's test bench

63 everyday tasks in the shape of real use (reminders, calendar, lists, tools, maths, coding, advice, venting, chat,
memory, questions about Opal and about a book chapter), run through any brain and scored, so each new brain or app
version can be compared with the last. Results: **https://chawtin01.github.io/IMPERIAL/bench/**

| File | What it is |
| --- | --- |
| `tasks.py` | The tasks, each with automatic checks and a rubric for the judge. Written fresh, never copied from real chats, because this repository is public |
| `run.py` | Runs the tasks through brains, scores them and saves the results |
| `index.html` | The results page, which reads the `bench-results` branch |

**Scoring.** Each answer gets its task's checks (the right tool, the right day and time, the key fact, no stock sign-off,
not too long for a nod, and so on), then gpt-oss-120b marks it 1 to 5 against the rubric. A task's score is the share of
checks passed averaged with the judge's mark, out of 100. Tasks that only need a tool line are scored by the checks alone.

**Brains.** `gguf:Opal-1` and `gguf:Opal-2` run Opal's own brains from their llama.cpp files in the private
`Chawtin01/Opal-GGUF` repo, with llama-server on the runner. `hf:` runs any Hugging Face model with transformers (the
untrained Qwen3, say), and `groq:` and `nvidia:` use those services.

**Prompts.** Brains get the prompt the app would send them: the short phone prompt from `training/compact_prompt.py`
(the same as `opal1Prompt()` in `app.js`) for `gguf:` and `hf:` brains, and the full `persona.js` and `tools.js` prompt for server brains.

**Running it.** The "Opal test bench" workflow runs by hand with any list of brains, on its own after "Train Opal-1" or
"Opal learns" uploads a new Opal-1 or Opal-2, and on changes to `persona.js` or `tools.js` when there's an NVIDIA key. Locally:

    python bench/run.py --brain gguf:Opal-1 --brain gguf:Opal-2 --brain groq:llama-3.3-70b-versatile --only reminders,maths

Secrets: `HF_TOKEN` for private models, `GROQ_API_KEY` and `NVIDIA_API_KEY` for server brains and the judge.
