const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { runInNewContext } = require('node:vm');

const window = {};
const source = require.resolve('../static/homepage/convergence-sequence-lines.js');
runInNewContext(readFileSync(source, 'utf8'), { window });

function recordDrawing(geometry) {
  let points, arcs;
  const context = {
    setTransform() {}, save() {}, restore() {}, beginPath() {}, stroke() {}, fill() {},
    createLinearGradient() { return { addColorStop() {} }; },
    clearRect() { points = []; arcs = []; },
    moveTo(x, y) { points.push({ x, y }); },
    lineTo(x, y) { points.push({ x, y }); },
    arc(...args) { arcs.push(args); },
  };
  const drawing = window.createConvergenceDrawing({ getContext: () => context });
  drawing.resize(geometry);
  return (activeTrack, activeProgress) => {
    const marker = drawing.draw({ activeTrack, activeProgress });
    return { marker, points, arc: arcs[0] };
  };
}

const distance = (a, b) => Math.hypot(b.x - a.x, b.y - a.y);
const quarter = Math.PI / 2;
const tracks = ['education', 'work', 'leadership', 'teaching'];

test('each line carries only its own milestones in chronological order', () => {
  const categories = { education: 'Education', work: 'Product', leadership: 'Leadership', teaching: 'Teaching' };
  const order = { work: [3, 4, 1, 2], leadership: [3, 4, 1, 2], education: [3, 2, 1], teaching: [3, 2, 1] };
  const groups = Object.entries(order).map(([track, milestones]) => ({
    dataset: { sequenceTrack: track, sequenceCategory: categories[track] },
    querySelectorAll(selector) {
      assert.equal(selector, '[data-sequence-evidence]');
      return milestones.map(n => ({ dataset: {
        beatOrder: String(n), beatPeriod: `202${n}`, beatLabel: `${track} ${n}`,
        beatTitle: `Title ${track} ${n}`, beatDetail: `Detail ${n}`,
      } }));
    },
  }));

  let top = 0, scroll, frame, drawing;
  const elements = {};
  const select = selector => elements[selector] ??= {
    querySelector: select, dataset: {}, toggleAttribute() {}, style: { setProperty() {} },
    classList: { add() {}, toggle() {} }, offsetHeight: 800,
    getBoundingClientRect: () => ({ left: 0, top, width: 800, height: 800 }),
  };
  const section = select('[data-convergence]');
  section.offsetHeight += 1000;
  const script = require.resolve('../static/homepage/convergence-sequence.js');
  runInNewContext(readFileSync(script, 'utf8'), {
    document: { querySelector: select, querySelectorAll: selector => selector === '[data-sequence-track]' ? groups : [] },
    window: {
      matchMedia: () => ({ matches: false, addEventListener() {} }),
      addEventListener(type, listener) { if (type === 'scroll') scroll = listener; },
      requestAnimationFrame(callback) { frame = callback; return 1; },
      createConvergenceDrawing: () => ({ resize() {}, draw(scene) { drawing = scene; } }),
    },
  });

  // Sample the midpoint of each milestone between 8% and 86% of the scroll.
  let index = 0;
  for (const [chapter, track] of tracks.entries()) {
    for (let n = 1; n <= order[track].length; n++) {
      top = -(80 + 780 * (index++ + 0.5) / 14);
      scroll();
      frame();
      assert.equal(drawing.activeTrack, track);
      assert.deepEqual(Array.from(drawing.completedTracks), tracks.slice(0, chapter));
      assert.equal(select('[data-convergence-chapter]').dataset.chapterTrack, track);
      assert.equal(select('[data-chapter-kicker]').textContent, `${categories[track]} · 202${n}`);
      assert.equal(select('[data-chapter-title]').textContent, `Title ${track} ${n}`);
      assert.equal(select('[data-marker-label-text]').textContent, `${track} ${n}`);
    }
  }
});

for (const [width, viewportHeight] of [[390, 844], [1440, 900]]) {
  const height = viewportHeight - (width <= 620 ? 62 : 65);
  const centerX = width / 2;
  const centerY = viewportHeight / 2;
  const radius = Math.min(width - 56, Math.max(314, 0.49 * viewportHeight), 430) / 2;
  const onRing = angle => ({ x: centerX + radius * Math.cos(angle), y: centerY + radius * Math.sin(angle) });
  const clockwise = (a, b) => (a.x - centerX) * (b.y - centerY) > (a.y - centerY) * (b.x - centerX);

  for (const [index, track] of tracks.entries()) {
    const name = `${track} at ${width}x${viewportHeight}`;
    const draw = recordDrawing({ width, height, centerX, centerY, radius });

    test(`${name} curves clockwise without corners`, () => {
      for (let step = 0; step < 100; step++) {
        const { points } = draw(track, step / 100);
        assert.ok(points.length >= 3);
        for (let i = 1; i < points.length; i++) {
          assert.ok(clockwise(points[i - 1], points[i]), `backward segment at ${step}%`);
          if (i < 2) continue;
          const a = points[i - 2], b = points[i - 1], c = points[i];
          const dot = (b.x - a.x) * (c.x - b.x) + (b.y - a.y) * (c.y - b.y);
          // Adjacent segments of a smooth stroke should never kink by 15 degrees.
          assert.ok(dot > Math.cos(Math.PI / 12) * distance(a, b) * distance(b, c),
            `sharp bend at ${step}%, point ${i - 1}`);
        }
      }
    });

    test(`${name} eases into its exact quarter`, () => {
      const start = Math.PI + index * quarter;
      let previous, speeds;
      for (let step = 0; step <= 100; step++) {
        const { marker, points, arc } = draw(track, step / 100);
        if (step === 100) {
          assert.deepEqual(arc, [centerX, centerY, radius, start, start + quarter]);
          assert.ok(distance(marker, onRing(start + quarter / 2)) < 1e-8);
          points.push(onRing(start), onRing(start + quarter));
        }
        const current = [points[0], marker, points.at(-1)];
        if (previous) {
          const nextSpeeds = current.map((point, i) => {
            assert.ok(clockwise(previous[i], point), `reversal at ${step}%`);
            return distance(previous[i], point);
          });
          if (step > 91) {
            assert.ok(nextSpeeds.every((speed, i) => speed <= speeds[i]), `acceleration at ${step}%`);
          }
          if (step === 100) {
            assert.ok(nextSpeeds.every((speed, i) => speed < speeds[i] / 2), 'abrupt stop');
          }
          speeds = nextSpeeds;
        }
        previous = current;
      }
    });
  }
}
