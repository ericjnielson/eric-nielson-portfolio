// Each entry records how many passes of each model are visible. The two
// timelines read the same frames, including their server-side completion times.
export function buildTimeline(diffusion, autoregressive, realtime, streaming) {
  const points = [{left: 0, right: 0, ms: 0}];
  let left = 0, right = 0;
  while (left < diffusion.length || right < (autoregressive?.length ?? 0)) {
    const a = diffusion[left], b = autoregressive?.[right];
    if (realtime) {
      // A stable tie break keeps even equal-timestamp passes inspectable.
      if (!b || (a && a.elapsedMs <= b.elapsedMs)) left++;
      else right++;
    } else {
      // While streaming, don't let the faster side get ahead in synchronized mode.
      if (streaming && (!a && diffusion.at(-1)?.answer === undefined ||
          autoregressive && !b && autoregressive.at(-1)?.answer === undefined)) break;
      if (a) left++;
      if (b) right++;
    }
    points.push({
      left, right,
      ms: Math.max(diffusion[left - 1]?.elapsedMs ?? 0, autoregressive?.[right - 1]?.elapsedMs ?? 0)
    });
  }
  return points;
}

export function pointAt(points, ms) {
  // At most 96 events. Catch up to the latest due event after a delayed timer.
  return Math.max(0, points.findLastIndex(point => point.ms <= ms));
}
