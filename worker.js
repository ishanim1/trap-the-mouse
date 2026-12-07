// Runs the Python game engine (the trapmouse package) in Pyodide, off the UI thread.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/";
importScripts(PYODIDE + "pyodide.js");

const ready = (async () => {
  const py = await loadPyodide({ indexURL: PYODIDE });
  const manifest = await (await fetch("py/manifest.json")).json();
  await Promise.all(manifest.files.map(async (f) => {
    const res = await fetch("py/" + f);
    if (!res.ok) throw new Error("could not load " + f);
    const path = "/app/" + f;
    py.FS.mkdirTree(path.slice(0, path.lastIndexOf("/")));
    py.FS.writeFile(path, await res.text());
  }));
  py.runPython('import sys; sys.path[:0] = ["/app/src", "/app"]; import webgame');
  return py;
})();

ready.then(() => postMessage({ ready: true }), (err) => postMessage({ ready: false, error: String(err) }));

onmessage = async (e) => {
  const { id, fn, args } = e.data;
  try {
    const py = await ready;
    py.globals.set("_request", JSON.stringify([fn, args]));
    postMessage({ id, result: JSON.parse(py.runPython("webgame.call(_request)")) });
  } catch (err) {
    postMessage({ id, error: String(err) });
  }
};
