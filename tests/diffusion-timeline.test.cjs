const { test, before } = require('node:test');
const assert = require('node:assert/strict');

let buildTimeline, pointAt, example;
before(async () => {
  ({ buildTimeline, pointAt } = await import('../static/diffusion-timeline.mjs'));
  ({ default: example } = await import('../static/diffusion-example.mjs'));
});

function trace(...times) {
  const frames = times.map(elapsedMs => ({elapsedMs}));
  frames.at(-1).answer = 'done';
  return frames;
}

test('real time merges completions, including consecutive passes on one side', () => {
  const left = trace(35, 95);
  const right = trace(10, 30, 60);
  const points = buildTimeline(left, right, true, false);
  assert.deepEqual(points.map(p => [p.left, p.right, p.ms]), [
    [0,0,0], [0,1,10], [0,2,30], [1,2,35], [1,3,60], [2,3,95]
  ]);
  assert.equal(pointAt(points, 9), 0);
  assert.equal(pointAt(points, 35), 3);
  assert.equal(pointAt(points, 94), 4);
  assert.equal(pointAt(points, 300), 5);
});

test('synchronized playback holds a fast side until the other frame is ready', () => {
  const left = trace(35, 95);
  const right = trace(10, 30, 60);
  assert.equal(buildTimeline([], right, false, true).length, 1);
  assert.equal(buildTimeline(left, [], false, true).length, 1);
  assert.equal(buildTimeline(left.slice(0,1), right, false, true).length, 2);
  assert.deepEqual(buildTimeline(left, right, false, true).map(p => [p.left, p.right]), [
    [0,0], [1,1], [2,2], [2,3]
  ]);
  assert.deepEqual(buildTimeline(right, left, false, true).at(-1), {left:3, right:2, ms:95});
});

test('solo mode and stopped partial runs can replay every available pass', () => {
  const left = trace(14, 25, 60).slice(0,2);
  for (const realtime of [false, true]) {
    assert.deepEqual(buildTimeline(left, null, realtime, true).at(-1), {left:2, right:0, ms:25});
    assert.deepEqual(buildTimeline(left, [], realtime, false).at(-1), {left:2, right:0, ms:25});
    assert.deepEqual(buildTimeline([], left, realtime, false).at(-1), {left:0, right:2, ms:25});
  }
});

test('tied timestamps retain both inspectable decisions', () => {
  const points = buildTimeline(trace(70), trace(70), true, false);
  assert.equal(points.length, 3);
  assert.equal(pointAt(points, 70), 2);
  assert.deepEqual(points[1], {left:1, right:0, ms:70});
  assert.deepEqual(points[2], {left:1, right:1, ms:70});
});

test('the introduction shows six passes and both recorded answers reach their stop markers', () => {
  const { frames, autoregressive, size } = example;
  for (const side of [frames, autoregressive]) {
    assert(side.length >= 6);
    assert(side.at(-1).answer.trim());
    assert.equal(side.at(-1).ended, true);
  }
  assert(autoregressive.length <= size);
  const stop = autoregressive.at(-1);
  assert.equal(stop.rows[0].top[0].id, 7); // LFM2 <|im_end|>
  assert.equal(stop.text, autoregressive.at(-2).text);
});

test('recorded replay preserves measured time and both outputs across views', () => {
  const { frames, autoregressive } = example;
  for (const side of [frames, autoregressive]) {
    side.forEach((frame, i) => {
      assert(Number.isFinite(frame.elapsedMs));
      assert(frame.elapsedMs > (side[i-1]?.elapsedMs ?? 0));
    });
  }
  const real = buildTimeline(frames, autoregressive, true, false);
  const sync = buildTimeline(frames, autoregressive, false, false);
  assert.equal(real.length, frames.length + autoregressive.length + 1);
  assert.equal(sync.length, Math.max(frames.length, autoregressive.length) + 1);
  assert.deepEqual(real.at(-1), sync.at(-1));
  for (const point of sync) {
    const other = real[pointAt(real, point.ms)];
    assert.equal(other.ms, point.ms);
    assert(other.left >= point.left && other.right >= point.right);
  }
});
