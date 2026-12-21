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
