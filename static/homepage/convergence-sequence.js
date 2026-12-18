(() => {
  const header = document.querySelector('[data-home-header]');
  const section = document.querySelector('[data-convergence]');
  const stage = section?.querySelector('[data-convergence-stage]');
  const canvas = stage?.querySelector('[data-convergence-canvas]');
  const orbit = stage?.querySelector('[data-convergence-orbit]');
  const proof = stage?.querySelector('[data-convergence-proof]');
  const hint = stage?.querySelector('[data-convergence-hint]');
  const chapterPanel = stage?.querySelector('[data-convergence-chapter]');
  const chapterKicker = chapterPanel?.querySelector('[data-chapter-kicker]');
  const chapterTitle = chapterPanel?.querySelector('[data-chapter-title]');
  const chapterNote = chapterPanel?.querySelector('[data-chapter-note]');
  const chapterAccomplishment = chapterPanel?.querySelector('[data-chapter-accomplishment]');
  const markerLabel = stage?.querySelector('[data-convergence-marker-label]');
  const markerText = markerLabel?.querySelector('[data-marker-label-text]');
  if (!stage || !canvas || !orbit || !proof || !chapterPanel || !markerLabel || !markerText) return;
  if (typeof window.createConvergenceDrawing !== 'function') return;

  const chapters = Array.from(document.querySelectorAll('[data-sequence-track]'), (element) => ({
    track: element.dataset.sequenceTrack,
    category: element.dataset.sequenceCategory || element.textContent.trim(),
    beats: Array.from(element.querySelectorAll('[data-sequence-evidence]'), ({ dataset }) => ({
      label: dataset.beatLabel,
      title: dataset.beatTitle,
      detail: dataset.beatDetail,
    })).filter(({ label, title, detail }) => label && title && detail),
  })).filter(({ track, beats }) => track && beats.length);
  if (!chapters.length) return;

  const tracks = chapters.map(({ track }) => track);
  const completedBefore = tracks.map((_, index) => tracks.slice(0, index));
  const beats = chapters.flatMap((chapter, chapterIndex) => chapter.beats.map((beat, beatIndex) => ({
    chapter, chapterIndex, beat, beatIndex,
  })));
  const staticMode = window.matchMedia('(prefers-reduced-motion: reduce), (max-height: 550px)');
  const properties = [
    '--scene-progress', '--intro-opacity', '--chapter-opacity',
    '--proof-opacity', '--hint-opacity', '--marker-opacity',
    '--label-x', '--label-y', '--leader-x', '--leader-y', '--leader-length', '--leader-angle',
  ];
  const directions = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
  const viewPadding = 12;
  const labelGap = 11;
  const introEnd = .08;
  const finalStart = .86;
  const drawnAt = .96;
  const clamp = (value, low = 0, high = 1) => Math.min(high, Math.max(low, value));

  let drawing;
  let geometry;
  let enabled = false;
  let frame = 0;
  let needsMeasurement = true;
  let activeBeat;
  let placement;

  function fade(progress, begin, end) {
    const fraction = clamp((progress - begin) / (end - begin));
    return fraction * fraction * (3 - 2 * fraction);
  }

  function setBeat(current) {
    if (current === activeBeat) return;
    activeBeat = current;
    placement = undefined;
    const { chapter, beat } = current ?? {};
    if (chapter) {
      chapterPanel.dataset.chapterTrack = chapter.track;
      stage.dataset.activeTrack = chapter.track;
    } else {
      delete chapterPanel.dataset.chapterTrack;
      delete stage.dataset.activeTrack;
    }
    if (chapterKicker) chapterKicker.textContent = chapter?.category ?? '';
    if (chapterTitle) chapterTitle.textContent = beat?.title ?? '';
    if (chapterNote) chapterNote.textContent = beat?.detail ?? '';
    if (chapterAccomplishment) chapterAccomplishment.textContent = beat?.label ?? '';
    markerText.textContent = beat?.label ?? '';
  }

  function placeMarker(point, opacity) {
    section.style.setProperty('--marker-opacity', point ? opacity : 0);
    if (!point || !opacity) return;

    if (!placement) {
      const labelBox = markerLabel.getBoundingClientRect();
      const panelBox = chapterPanel.getBoundingClientRect();
      const canvasBox = canvas.getBoundingClientRect();
      placement = {
        width: labelBox.width,
        height: labelBox.height,
        panel: {
          left: panelBox.left - canvasBox.left - 5,
          right: panelBox.right - canvasBox.left + 5,
          top: panelBox.top - canvasBox.top - 5,
          bottom: panelBox.bottom - canvasBox.top + 5,
        },
        direction: null,
      };
    }
    const { width, height, panel } = placement;
    const fromCenterX = point.x - geometry.centerX;
    const fromCenterY = point.y - geometry.centerY;
    const radialLength = Math.hypot(fromCenterX, fromCenterY) || 1;
    let best;

    for (const direction of directions) {
      const [dx, dy] = direction;
      const left = clamp(point.x + dx * (labelGap + width / 2) - width / 2, viewPadding, geometry.width - width - viewPadding);
      const top = clamp(point.y + dy * (labelGap + height / 2) - height / 2, viewPadding, geometry.height - height - viewPadding);
      const right = left + width;
      const bottom = top + height;
      const leaderX = clamp(point.x, left, right) - point.x;
      const leaderY = clamp(point.y, top, bottom) - point.y;
      const length = Math.hypot(leaderX, leaderY);
      const overlapX = Math.max(0, Math.min(right, panel.right) - Math.max(left, panel.left));
      const overlapY = Math.max(0, Math.min(bottom, panel.bottom) - Math.max(top, panel.top));
      const outward = length ? (leaderX * fromCenterX + leaderY * fromCenterY) / (length * radialLength) : -1;
      // Keep the short connector clear of the marker, prefer the outside of the orbit,
      // and retain the current side until another position is noticeably better.
      const score = length + overlapX * overlapY * .22 + Math.max(0, 8 - length) * 11
        - outward * 15 - (direction === placement.direction ? 5 : 0);
      if (!best || score < best.score) best = { left, top, length, leaderX, leaderY, score, direction };
    }

    placement.direction = best.direction;
    section.style.setProperty('--label-x', `${best.left}px`);
    section.style.setProperty('--label-y', `${best.top}px`);
    section.style.setProperty('--leader-x', `${point.x}px`);
    section.style.setProperty('--leader-y', `${point.y}px`);
    section.style.setProperty('--leader-length', `${best.length}px`);
    section.style.setProperty('--leader-angle', `${Math.atan2(best.leaderY, best.leaderX)}rad`);
  }

  function render() {
    frame = 0;
    if (!enabled) return;

    if (needsMeasurement) {
      const canvasBox = canvas.getBoundingClientRect();
      const orbitBox = orbit.getBoundingClientRect();
      if (!canvasBox.width || !canvasBox.height || !orbitBox.width || !orbitBox.height) return;
      geometry = {
        width: canvasBox.width,
        height: canvasBox.height,
        centerX: orbitBox.left + orbitBox.width / 2 - canvasBox.left,
        centerY: orbitBox.top + orbitBox.height / 2 - canvasBox.top,
        radius: Math.min(orbitBox.width, orbitBox.height) / 2,
        pixelRatio: window.devicePixelRatio || 1,
      };
      drawing.resize(geometry);
      needsMeasurement = false;
      placement = undefined;
    }

    const travel = section.offsetHeight - stage.offsetHeight;
    const progress = travel > 0 ? clamp(-section.getBoundingClientRect().top / travel) : 1;
    const inStory = progress >= introEnd && progress < finalStart;
    const finished = progress >= finalStart;
    const storyPosition = clamp((progress - introEnd) / (finalStart - introEnd)) * beats.length;
    const beatIndex = Math.floor(storyPosition);
    const beatProgress = storyPosition - beatIndex;
    const current = inStory ? beats[beatIndex] : undefined;
    const chapterProgress = current ? (current.beatIndex + beatProgress) / current.chapter.beats.length : 0;
    const introOpacity = 1 - fade(progress, .035, introEnd);
    const chapterOpacity = current ? fade(beatProgress, .015, .18) * (1 - fade(beatProgress, .82, .985)) : 0;
    const proofOpacity = fade(progress, .865, .925);
    const values = [progress, introOpacity, chapterOpacity, proofOpacity, introOpacity];
    values.forEach((value, index) => section.style.setProperty(properties[index], value));

    section.classList.toggle('is-converged', finished);
    header?.toggleAttribute('inert', progress > .025 && !finished);
    proof.toggleAttribute('inert', proofOpacity < .05);
    hint?.toggleAttribute('inert', introOpacity < .05);
    chapterPanel.toggleAttribute('inert', chapterOpacity < .05);
    setBeat(current);
    const position = drawing.draw({
      activeTrack: finished ? undefined : current?.chapter.track ?? tracks[0],
      activeProgress: clamp(chapterProgress / drawnAt),
      completedTracks: finished ? tracks : completedBefore[current?.chapterIndex ?? 0],
      finished,
    });
    placeMarker(position, chapterOpacity);
  }

  function queueRender() {
    if (enabled && !frame) frame = window.requestAnimationFrame(render);
  }

  function measureAndRender() {
    needsMeasurement = true;
    queueRender();
  }

  function applyDisplayMode() {
    if (staticMode.matches) {
      enabled = false;
      if (frame) window.cancelAnimationFrame(frame);
      frame = 0;
      section.classList.remove('is-enhanced', 'is-converged');
      properties.forEach((property) => section.style.removeProperty(property));
      header?.removeAttribute('inert');
      proof.removeAttribute('inert');
      hint?.removeAttribute('inert');
      chapterPanel.setAttribute('inert', '');
      setBeat(undefined);
      return;
    }

    drawing = drawing || window.createConvergenceDrawing(canvas);
    if (!drawing) return;
    enabled = true;
    section.classList.add('is-enhanced');
    needsMeasurement = true;
    render();
  }

  window.addEventListener('scroll', queueRender, { passive: true });
  window.addEventListener('resize', measureAndRender);
  window.addEventListener('pageshow', measureAndRender);
  window.addEventListener('hashchange', queueRender);
  staticMode.addEventListener('change', applyDisplayMode);
  if (typeof ResizeObserver === 'function') {
    const resizeObserver = new ResizeObserver(measureAndRender);
    for (const element of [section, stage, orbit, chapterPanel, markerLabel]) resizeObserver.observe(element);
  }
  applyDisplayMode();
})();
