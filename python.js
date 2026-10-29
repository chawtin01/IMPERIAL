// Real Python for Opal, run on the phone with Pyodide (Python compiled for the web), free and offline once loaded.
// It runs in a worker, so a long sum never freezes the app, and is stopped after a minute.
// numpy, pandas, sympy, matplotlib and the rest of Pyodide's packages load the first time code imports them.

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.27.2/full/";

const WORKER = `
importScripts("${PYODIDE}pyodide.js");
let ready = null;
const start = () => (ready ??= loadPyodide({ indexURL: "${PYODIDE}" }));
self.onmessage = async ({ data: code }) => {
  let out = "";
  try {
    const py = await start();
    py.setStdout({ batched: (s) => (out += s + "\\n") });
    py.setStderr({ batched: (s) => (out += s + "\\n") });
    await py.loadPackagesFromImports(code);
    // Charts: show() saves each open figure as a PNG instead of opening a window.
    py.globals.set("_charts", py.toPy([]));
    if (/matplotlib|pyplot/.test(code)) await py.runPythonAsync(\`
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, io, base64
def _show(*a, **k):
    for n in plt.get_fignums():
        buf = io.BytesIO()
        plt.figure(n).savefig(buf, format="png", dpi=90, bbox_inches="tight")
        _charts.append(base64.b64encode(buf.getvalue()).decode())
    plt.close("all")
plt.show = _show
\`);
    const value = await py.runPythonAsync(code);
    if (/matplotlib|pyplot/.test(code)) await py.runPythonAsync("plt.show()");
    const charts = py.globals.get("_charts").toJs();
    self.postMessage({ out, value: value === undefined || value === null ? "" : String(value), charts });
  } catch (err) {
    self.postMessage({ out, error: String(err.message ?? err).split("\\n").slice(-12).join("\\n") });
  }
};`;

let worker = null;
export async function runPython(code, timeout = 60000) {
  worker ??= new Worker(URL.createObjectURL(new Blob([WORKER], { type: "text/javascript" })));
  const running = worker;
  return await new Promise((resolve) => {
    const timer = setTimeout(() => {
      // A stuck program can't be interrupted, so the worker is thrown away and a fresh one starts next time.
      running.terminate();
      if (worker === running) worker = null;
      resolve({ out: "", error: `It was still running after ${timeout / 1000} seconds, so it was stopped.` });
    }, timeout);
    running.onmessage = ({ data }) => { clearTimeout(timer); resolve(data); };
    running.onerror = (e) => { clearTimeout(timer); running.terminate(); if (worker === running) worker = null; resolve({ out: "", error: e.message || "Python couldn't start" }); };
    running.postMessage(code);
  });
}
