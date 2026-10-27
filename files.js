// Turns a file the user shares into plain text Opal can read.
// PDFs, Word documents and spreadsheets are opened with free libraries, loaded only the first time one is needed.

const PDFJS = "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build";
const MAMMOTH = "https://cdn.jsdelivr.net/npm/mammoth@1.8.0/mammoth.browser.min.js";
const SHEETJS = "https://cdn.jsdelivr.net/npm/xlsx@0.18.5/xlsx.mjs";

// Up to about two million characters: room for a long novel.
export const MAX_FILE_TEXT = 2000000;

const ext = (name) => (name.match(/\.(\w+)$/)?.[1] ?? "").toLowerCase();

export function isPhoto(file) {
  return /^image\//.test(file.type) && !/svg/.test(file.type);
}

// Reads a file and returns { name, text }. Throws with a plain message if it can't be read.
export async function readFile(file) {
  const kind = ext(file.name);
  let text;
  if (kind === "pdf" || file.type === "application/pdf") text = await readPdf(file);
  else if (kind === "docx") text = await readWord(file);
  else if (["xlsx", "xls", "ods", "numbers"].includes(kind)) text = await readSheet(file);
  else if (["doc", "ppt", "pptx", "key", "pages", "zip", "heic", "mp3", "m4a", "mov", "mp4"].includes(kind))
    throw new Error(`Opal can't read .${kind} files yet. PDFs, Word (.docx), spreadsheets and text files work.`);
  else {
    text = await file.text();
    if (/[\x00-\x08]/.test(text.slice(0, 2000))) throw new Error("it isn't a text file Opal can read");
  }
  text = text.replace(/\r\n?/g, "\n").replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
  if (!text) throw new Error("there's no readable text in it (it may be a scan or a picture)");
  return { name: file.name, text: text.slice(0, MAX_FILE_TEXT), cut: text.length > MAX_FILE_TEXT };
}

// File text is kept in IndexedDB, which has room for whole books. Chats only keep each file's id and name.
const db = new Promise((resolve, reject) => {
  const open = indexedDB.open("imperial-files", 1);
  open.onupgradeneeded = () => open.result.createObjectStore("texts");
  open.onsuccess = () => resolve(open.result);
  open.onerror = () => reject(open.error);
});

function texts(mode, fn) {
  return db.then((d) => new Promise((resolve, reject) => {
    const req = fn(d.transaction("texts", mode).objectStore("texts"));
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  }));
}

export const saveFileText = (id, text) => texts("readwrite", (s) => s.put(text, id));
export const loadFileText = (id) => texts("readonly", (s) => s.get(id));
export const deleteFileText = (id) => texts("readwrite", (s) => s.delete(id));

// Every stored file text as { id: text }, for backups.
export async function allFileTexts() {
  const d = await db;
  return new Promise((resolve, reject) => {
    const out = {};
    const req = d.transaction("texts").objectStore("texts").openCursor();
    req.onsuccess = () => { const c = req.result; if (!c) return resolve(out); out[c.key] = c.value; c.continue(); };
    req.onerror = () => reject(req.error);
  });
}

async function readPdf(file) {
  const pdfjs = await import(`${PDFJS}/pdf.min.mjs`);
  pdfjs.GlobalWorkerOptions.workerSrc = `${PDFJS}/pdf.worker.min.mjs`;
  const pdf = await pdfjs.getDocument({ data: new Uint8Array(await file.arrayBuffer()) }).promise;
  const pages = [];
  for (let i = 1; i <= pdf.numPages; i++) {
    const content = await (await pdf.getPage(i)).getTextContent();
    // Keep line breaks where the PDF has them, so tables and lists stay readable.
    pages.push(content.items.map((item) => item.str + (item.hasEOL ? "\n" : "")).join(""));
    if (pages.join("").length > MAX_FILE_TEXT) break;
  }
  return pages.map((p, i) => `[Page ${i + 1}]\n${p}`).join("\n\n");
}

let mammothLoading;
async function readWord(file) {
  mammothLoading ??= new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = MAMMOTH;
    s.onload = resolve;
    s.onerror = () => { mammothLoading = null; reject(new Error("couldn't load the Word reader")); };
    document.head.append(s);
  });
  await mammothLoading;
  return (await window.mammoth.extractRawText({ arrayBuffer: await file.arrayBuffer() })).value;
}

async function readSheet(file) {
  const XLSX = await import(SHEETJS);
  const book = XLSX.read(new Uint8Array(await file.arrayBuffer()));
  return book.SheetNames.map((name) => `[Sheet: ${name}]\n${XLSX.utils.sheet_to_csv(book.Sheets[name])}`).join("\n\n");
}
