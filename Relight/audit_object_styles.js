// Import on objects_rt.html?audit=1. The viewer loads scan/sample<seq>.rgbd.
// This module runs only on request. It does not modify packets or live capture.
const fields = ['top', 'table', 'fabric', 'seat', 'rim', 'blind', 'mug'];

function differences(a, b) {
  let count = 0;
  for (let i = 0; i < a.length; i += 4) {
    const delta = Math.abs(a[i] - b[i]) + Math.abs(a[i+1] - b[i+1]) + Math.abs(a[i+2] - b[i+2]);
    if (delta > 30) count++;
  }
  return count;
}

export async function auditStyles(sequences) {
  const byId = id => document.getElementById(id);
  const canvas = document.querySelector('canvas');
  if (typeof window.capture !== 'function' || !byId('options') || !canvas) {
    throw Error('Open objects_rt.html?audit=1 and wait for the viewer to initialize');
  }
  const gl = canvas.getContext('webgl2');
  // Match the unpremultiplied RGB in a PNG export, including translucent edges.
  const copy = document.createElement('canvas');
  const ctx = copy.getContext('2d', {willReadFrequently: true});
  const report = [];
  function read() {
    byId('power').dispatchEvent(new Event('input'));
    ctx.drawImage(canvas, 0, 0);
    const err = gl.getError();
    if (err || gl.isContextLost()) throw Error('WebGL read failed (' + err + ')');
    return ctx.getImageData(0, 0, copy.width, copy.height).data;
  }

  for (const seq of sequences) {
    if (!Number.isSafeInteger(seq) || seq < 0) throw Error('Expected a nonnegative sample number');
    await window.capture(seq);
    copy.width = canvas.width;
    copy.height = canvas.height;
    ctx.globalCompositeOperation = 'copy';
    byId('mode').value = 'remat';
    byId('power').value = '1';
    byId('restore').click();
    const off = read();
    const styles = {};
    let tops;
    for (const key of fields) {
      const control = byId(key);
      if (control.disabled) continue;
      control.value = '1';
      const first = read();
      control.value = '2';
      const second = read();
      control.value = '0';
      styles[key] = {
        vsOff: [differences(first, off), differences(second, off)],
        between: differences(first, second),
      };
      if (key === 'top') tops = [first, second];
      // A desk model includes a finish. A changed top alone proves nothing
      // about whether the drawers, legs or side panels were visible.
      if (key === 'table' && tops) {
        styles[key].vsTopOnly = [differences(first, tops[0]), differences(second, tops[1])];
      }
    }
    for (const key of fields) if (!byId(key).disabled) byId(key).value = '1';
    read();
    byId('restore').click();
    const restored = read().every((byte, i) => byte === off[i]);
    report.push({seq, restored, styles});
  }
  return report;
}

// On objects_rt.html?audit=1, replay one saved packet without changing the
// file. Only bit 7 and the presence of the optional label tail vary.
export async function auditWallLabels(url) {
  if (!window.loadAuditPacket) throw Error('Open objects_rt.html?audit=1 first');
  const response = await fetch(url);
  if (!response.ok) throw Error('Cannot read RGB-D sample');
  const buf = await response.arrayBuffer();
  const bytes = new DataView(buf).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, bytes)));
  const size = header.objectBytes;
  if (!size || size !== header.intr[4] * header.intr[5] / 4) throw Error('Expected object labels');
  const body = buf.slice(4 + bytes, -size);
  const ids = new Uint8Array(buf, buf.byteLength - size).map(v => v & 127);
  const marked = ids.map(v => v | 128);
  const canvas = document.querySelector('canvas'), gl = canvas.getContext('webgl2');
  const byId = id => document.getElementById(id);
  async function draw(labels, brick) {
    header.reset = true;
    header.stamp++;
    const meta = {...header};
    if (!labels) {
      delete meta.objects;
      delete meta.objectBytes;
    }
    const json = new TextEncoder().encode(JSON.stringify(meta));
    const prefix = new DataView(new ArrayBuffer(4));
    prefix.setUint32(0, json.length, true);
    await window.loadAuditPacket(await new Blob([prefix, json, body, labels || '']).arrayBuffer());
    byId('mode').value = 'remat';
    byId('power').value = 1;
    byId('restore').click();
    document.querySelector('fieldset input').checked = brick;
    if (!brick) {
      for (const key of ['top', 'fabric', 'rim', 'blind', 'mug']) {
        if (!byId(key).disabled) byId(key).value = 1;
      }
    }
    byId('power').dispatchEvent(new Event('input'));
    if (gl.getError() || gl.isContextLost()) throw Error('WebGL render failed');
    return canvas.toDataURL();
  }
  try {
    const plain = await draw(ids, false);
    const sameObjects = plain === await draw(marked, false);
    const brick = await draw(marked, true);
    const legacy = await draw(null, true);
    const cleared = await draw(ids, true);
    // Legacy frames also lack the tracked floor. Compare the same legacy
    // frame after two different histories to isolate stale texture state.
    const noStaleWall = legacy === await draw(null, true);
    return {sameObjects, noStaleWall, wallChanged: brick !== cleared};
  } finally {
    byId('restore').click();
  }
}
