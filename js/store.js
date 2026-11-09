/*
 * Local storage on this computer (IndexedDB). Nothing leaves the browser.
 *   records: one entry per analysed image (prediction, maps, small images, clinician review)
 *   models:  optional copy of the loaded model, so it does not have to be chosen again
 */
(function () {
  "use strict";
  const DB_NAME = "faf-gene-assistant";
  const VERSION = 1;
  let dbp = null;

  function open() {
    if (dbp) return dbp;
    dbp = new Promise((resolve, reject) => {
      let req;
      try { req = indexedDB.open(DB_NAME, VERSION); } catch (e) { reject(e); return; }
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains("records")) {
          const s = db.createObjectStore("records", { keyPath: "id" });
          s.createIndex("createdAt", "createdAt");
        }
        if (!db.objectStoreNames.contains("models")) db.createObjectStore("models");
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    return dbp;
  }

  async function tx(store, mode, fn) {
    const db = await open();
    return new Promise((resolve, reject) => {
      const t = db.transaction(store, mode);
      const s = t.objectStore(store);
      let result;
      Promise.resolve(fn(s)).then(r => { result = r; });
      t.oncomplete = () => resolve(result);
      t.onerror = () => reject(t.error);
      t.onabort = () => reject(t.error);
    });
  }

  const req2p = r => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });

  const Store = {
    async available() {
      try { await open(); return true; } catch (e) { return false; }
    },
    put(rec) { return tx("records", "readwrite", s => req2p(s.put(rec))); },
    get(id) { return tx("records", "readonly", s => req2p(s.get(id))); },
    del(id) { return tx("records", "readwrite", s => req2p(s.delete(id))); },
    clear() { return tx("records", "readwrite", s => req2p(s.clear())); },
    // everything except the large display image, newest first
    async list() {
      const all = await tx("records", "readonly", s => req2p(s.getAll()));
      return all.map(r => { const { display, ...rest } = r; return rest; })
                .sort((a, b) => b.createdAt - a.createdAt);
    },
    async all() { return tx("records", "readonly", s => req2p(s.getAll())); },
    saveModel(obj) { return tx("models", "readwrite", s => req2p(s.put(obj, "current"))); },
    loadModel() { return tx("models", "readonly", s => req2p(s.get("current"))); },
    forgetModel() { return tx("models", "readwrite", s => req2p(s.delete("current"))); },
    async usage() {
      try { return await navigator.storage.estimate(); } catch (e) { return null; }
    },
  };
  window.FAFStore = Store;
})();
