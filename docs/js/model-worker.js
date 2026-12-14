// Runs the LightGBM model off the main thread.
//
// The trees are 16 MB of JSON (570k nodes): parsing that costs a few hundred milliseconds on a
// desktop and seconds on a phone, plus ~150 MB of heap. docs/data/model.bin holds the same trees as
// typed-array columns (pipeline/modelbin.py), which the loader takes views over without parsing.
// model.json stays as the fallback and as the input for pipeline/scorecard.py.
import { DelayModel } from './model.js';

let ready = null;
// A failed load is retried by the next lookup, so the rejected promise isn't cached.
const getModel = () => (ready ??= (async () => {
  try {
    const res = await fetch(new URL('../data/model.bin', import.meta.url));
    if (!res.ok) throw new Error('model.bin unavailable');
    return DelayModel.fromBinary(await res.arrayBuffer());
  } catch {
    const res = await fetch(new URL('../data/model.json', import.meta.url));
    if (!res.ok) throw new Error('model.json unavailable');
    return new DelayModel(await res.json());
  }
})().catch((err) => { ready = null; throw err; }));

// Start loading as soon as the worker is created, so a lookup usually finds it ready.
getModel().catch(() => {});

self.onmessage = async (e) => {
  const { id, row } = e.data;
  try {
    self.postMessage({ id, result: (await getModel()).predict(row) });
  } catch (err) {
    self.postMessage({ id, error: String(err.message ?? err) });
  }
};
