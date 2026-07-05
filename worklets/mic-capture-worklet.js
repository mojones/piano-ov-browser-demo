class MicCaptureProcessor extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(2048); this.n = 0; }
  process(inputs) {
    const input = inputs[0]; if (!input || input.length === 0 || input[0].length === 0) return true;
    const frames = input[0].length; const channels = input.length;
    for (let i = 0; i < frames; i++) {
      let s = 0; for (let c = 0; c < channels; c++) s += input[c][i] || 0; this.buf[this.n++] = s / channels;
      if (this.n === this.buf.length) { this.port.postMessage(this.buf, [this.buf.buffer]); this.buf = new Float32Array(2048); this.n = 0; }
    }
    return true;
  }
}
registerProcessor('mic-capture-worklet', MicCaptureProcessor);
