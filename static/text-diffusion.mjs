// Each mask replaces one whole word regardless of its length or subword count.
const blanks = /^(?:_{2,}|\[mask\])$/i;
const word = /^\p{L}/u;
const separator = /(\[mask\]|_{2,}|[\p{L}\p{M}]+(?:['’\-][\p{L}\p{M}]+)*)/giu;

export class Sentence {
  constructor(text, initial = [], random = Math.random) {
    this.parts = text.trim().split(separator).filter(Boolean);
    this.slots = [];
    this.gaps = [];
    this.order = [];
    this.parts.forEach((part, i) => {
      if (blanks.test(part)) this.gaps.push(i);
      else if (word.test(part)) this.order.push(i);
      else return;
      this.slots.push(i);
    });
    // A single shuffled order makes the slider reversible and masks nested.
    for (let i = this.order.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [this.order[i], this.order[j]] = [this.order[j], this.order[i]];
    }
    const preset = initial.map(n => this.slots[n - 1]).filter(i => this.order.includes(i));
    this.order = [...preset, ...this.order.filter(i => !preset.includes(i))];
    this.setNoise(preset.length);
  }

  setNoise(count) {
    this.masked = new Set([...this.gaps, ...this.order.slice(0, count)]);
    this.history = [];
  }

  // Form the model input before sending it to the prediction worker.
  context() {
    const visible = this.parts.slice();
    for (const record of this.history) visible[record.index] = record.word;
    for (const index of this.masked) visible[index] = null;
    return visible;
  }

  get hiddenWords() {
    return this.order.filter(i => this.masked.has(i)).length;
  }

  hide(index) {
    if (!this.slots.includes(index)) return;
    this.masked.add(index);
    this.history = this.history.filter(item => item.index !== index);
    this.sortMasksFirst();
  }

  sortMasksFirst() {
    this.order.sort((a, b) => Number(this.masked.has(b)) - Number(this.masked.has(a)));
  }

  fill({ index, top }) {
    if (!this.masked.delete(index)) throw new Error('The selected word is already visible.');
    const original = this.gaps.includes(index) ? null : this.parts[index];
    this.history.push({ index, original, ...top[0] });
    this.sortMasksFirst();
  }

  restore() {
    for (const { index } of this.history) this.masked.add(index);
    this.history = [];
    this.sortMasksFirst();
  }
}
