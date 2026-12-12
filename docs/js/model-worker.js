// Runs the LightGBM model off the main thread.
// model.json is 24MB of JSON (~850k tree nodes): parsing it costs a few hundred
// milliseconds on a desktop and several seconds on a phone. Doing that in a
// worker keeps the page responsive while the visitor is typing a flight number.
import { DelayModel } from './model.js';

let ready = null;
// A failed load is retried by the next lookup, so the rejected promise isn't cached.
const getModel = () => (ready ??= (async () => {
  const res = await fetch(new URL('../data/model.json', import.meta.url));
  if (!res.ok) throw new Error('model.json unavailable');
  return new DelayModel(await res.json());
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
