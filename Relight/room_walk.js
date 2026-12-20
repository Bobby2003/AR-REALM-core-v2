import * as THREE from 'three';

// The recorded path supplies camera transforms only. Every view is rendered from the scene.
export class RoomWalk {
  constructor(canvas) {
    this.canvas = canvas;
    this.bar = document.getElementById('walk');
    this.scrub = document.getElementById('progress');
    this.playButton = document.getElementById('play');
    this.enabled = false;
    this.playButton.onclick = () => this.play(!this.playing);
    document.getElementById('reset').onclick = () => this.reset();
    document.getElementById('full').onclick = () => this.fullscreen();
    this.scrub.oninput = () => {
      this.play(false);
      this.position = +this.scrub.value;
      this.onPath = true;
    };
    this.reset();
    canvas.addEventListener('pointerdown', e => {
      if (!this.enabled || !e.isPrimary) return;
      canvas.setPointerCapture(e.pointerId);
      this.drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey };
    });
    canvas.addEventListener('lostpointercapture', () => { this.drag = null; });
    canvas.addEventListener('contextmenu', e => e.preventDefault());
    canvas.addEventListener('pointermove', e => {
      if (!this.enabled || !this.drag || !canvas.hasPointerCapture(e.pointerId)) return;
      const dx = (e.clientX - this.drag.x) / innerHeight;
      const dy = (e.clientY - this.drag.y) / innerHeight;
      this.drag.x = e.clientX;
      this.drag.y = e.clientY;
      if (this.drag.pan) {
        this.x = THREE.MathUtils.clamp(this.x - dx * 0.5, -0.11, 0.11);
        this.y = THREE.MathUtils.clamp(this.y - dy * 0.5, -0.08, 0.08);
      } else {
        this.yaw = THREE.MathUtils.clamp(this.yaw - dx, -0.23, 0.23);
        this.pitch = THREE.MathUtils.clamp(this.pitch + dy, -0.17, 0.17);
      }
    });
    canvas.addEventListener('wheel', e => {
      if (!this.enabled) return;
      e.preventDefault();
      this.z = THREE.MathUtils.clamp(this.z - e.deltaY * 0.00025, -0.12, 0.15);
    }, { passive: false });
    canvas.ondblclick = () => this.reset();
    window.addEventListener('keydown', e => {
      if (!this.enabled || e.repeat || e.target.closest('button, input, select')) return;
      if (e.code === 'Space') { e.preventDefault(); this.play(!this.playing); }
      if (e.code === 'KeyF') this.fullscreen();
      if (e.code === 'Home') this.reset();
    });
  }

  fullscreen() {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen();
  }

  reset() {
    this.x = this.y = this.z = this.pitch = this.yaw = 0;
    this.onPath = false;
    this.position = this.start || 0;
    this.scrub.value = this.position;
    this.play(false);
  }

  play(active) {
    this.playing = active && !!this.path;
    if (this.playing && this.position >= this.path.length - 1) this.position = 0;
    this.playButton.textContent = this.playing ? '暂停' : '漫游';
    this.lastTime = performance.now();
  }

  async load(spec, frame) {
    if (this.key === spec.key) return;
    this.key = spec.key;
    this.path = null;
    this.reset();
    this.playButton.disabled = this.scrub.disabled = true;
    try {
      const response = await fetch(new URL('/path', spec.url));
      if (!response.ok) return;
      const data = await response.json();
      if (this.key !== spec.key) return;
      this.path = data.poses.map(p => ({
        center: new THREE.Vector3().fromArray(p),
        rotation: new THREE.Quaternion().fromArray(p, 3).normalize(),
      }));
      this.scrub.max = this.path.length - 1;
      this.start = THREE.MathUtils.clamp(frame - data.start, 0, this.path.length - 1);
      this.position = this.start;
      this.scrub.value = this.position;
      this.playButton.disabled = this.scrub.disabled = false;
    } catch { /* Older servers still support local look-around. */ }
  }

  setEnabled(enabled) {
    if (this.enabled === enabled) return;
    this.enabled = enabled;
    this.bar.hidden = !enabled;
    document.body.classList.toggle('explore', enabled);
    if (!enabled) this.play(false);
  }

  pose(original) {
    if (!this.enabled) return original;
    const now = performance.now();
    if (this.playing) {
      this.position = Math.min(this.path.length - 1, this.position + Math.min(80, now - this.lastTime) * 0.012);
      this.onPath = true;
      this.scrub.value = this.position;
      if (this.position >= this.path.length - 1) this.play(false);
    }
    this.lastTime = now;
    const matrix = new THREE.Matrix4().fromArray(original).transpose();
    if (this.onPath && this.path) {
      const i = Math.floor(this.position);
      const a = this.path[i], b = this.path[Math.min(i + 1, this.path.length - 1)];
      const fraction = this.position - i;
      const rotation = a.rotation.clone().slerp(b.rotation, fraction);
      matrix.makeRotationFromQuaternion(rotation).setPosition(a.center.clone().lerp(b.center, fraction));
    }
    matrix.multiply(new THREE.Matrix4().makeTranslation(this.x, this.y, this.z));
    matrix.multiply(new THREE.Matrix4().makeRotationY(this.yaw));
    matrix.multiply(new THREE.Matrix4().makeRotationX(this.pitch));
    return matrix.transpose().toArray();
  }
}
