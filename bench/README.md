# Opal's test bench

85 everyday tasks in the shape of real use (reminders, calendar, lists, tools, maths, coding, advice, venting, chat,
memory, questions about Opal and about a book chapter), plus the jobs where the system round the brain matters most:
a whole novel far bigger than a free brain is sent at once, memories that change over time, and sums in several steps.
They run through any brain and are scored, so each new brain or app
version can be compared with the last. Results: **https://chawtin01.github.io/IMPERIAL/bench/**

| File | What it is |
| --- | --- |
| `tasks.py` | The tasks, each with automatic checks and a rubric for the judge. Written fresh, never copied from real chats, because this repository is public |
| `run.py` | Runs the tasks through brains, scores them and saves the results |
| `book.py` | "The Saltmarsh Light", a 53,000-word novel the script writes itself (so it's original), with facts planted in particular chapters |
| `mind_cli.mjs` | Runs the app's own `mind.js` and `tools.js` in Node, so the bench builds exactly the prompt the app would |
| `retrieval.py` | Scores what Opal is given to read, without a brain or API key: is the evidence there, and are stale memories gone? |
| `mind_test.mjs` | Checks `mind.js`'s judgement: which facts replace which, and which messages get which strategy |
| `index.html` | The results page, which reads the `bench-results` branch |

**Scoring.** Each answer gets its task's checks (the right tool, the right day and time, the key fact, no stock sign-off,
not too long for a nod, and so on), then gpt-oss-120b marks it 1 to 5 against the rubric. A task's score is the share of
checks passed averaged with the judge's mark, out of 100. Tasks that only need a tool line are scored by the checks alone.

**Brains.** `gguf:Opal-1` and `gguf:Opal-2` run Opal's own brains from their llama.cpp files in the private
`Chawtin01/Opal-GGUF` repo, with llama-server on the runner. `opal:Opal-Cloud` calls Opal Cloud through its Cloudflare worker. `hf:` runs any Hugging Face model with transformers (the
untrained Qwen3, say), and `groq:` and `nvidia:` use those services.

**Prompts.** Brains get the prompt the app would send them: the short phone prompt from `training/compact_prompt.py`
(the same as `opal1Prompt()` in `app.js`) for `gguf:` and `hf:` brains, and the full `persona.js` and `tools.js` prompt for server brains.

**Before and after.** `--arch baseline` answers the way the app did before `mind.js` (every memory in one flat list,
long files cut by shared words); `--arch smart` is the app now (dated memories where a newer fact replaces an older one,
a chapter map plus keyword-and-meaning passages, a second look in the file on request, sums worked out with tools, and
one check of the answer for sums, plans and questions about files). Both run the tools the bench can (calc, python, and
read on a shared file) until there's an answer, as the app does. The answer check uses the brain being tested, so no
stronger model helps; the app uses a second free brain for it. Pull requests that change `mind.js` or the bench run both.

**The frontier yardstick.** With a `GEMINI_API_KEY` secret (a free key from Google AI Studio), pull requests also run
`gemini:auto`, Google's newest Pro model, as it is: no `mind.js`, and every shared file sent whole however long (the
brute-force approach). It's only compared with, never trained on, so it stays within Google's terms and Opal's rule of
never learning from Claude, GPT or Gemini.

**Running it.** The "Opal test bench" workflow runs by hand with any list of brains, on its own after "Train Opal-1" or
"Opal learns" uploads a new Opal-1 or Opal-2, and on changes to `persona.js` or `tools.js` when there's an NVIDIA key. Locally:

    python bench/run.py --brain gguf:Opal-1 --brain gguf:Opal-2 --brain groq:auto --only reminders,maths
    python bench/run.py --brain nvidia:nvidia/nemotron-3-super-120b-a12b --arch baseline --arch smart --only "long book,memory updates"
    python bench/retrieval.py        # no keys needed
    node bench/mind_test.mjs

To rank book passages by meaning as the app does, `cd bench && npm install`, then set `BENCH_MEANING=1`.

Secrets: `HF_TOKEN` for private models, `GROQ_API_KEY` and `NVIDIA_API_KEY` for server brains and the judge.
