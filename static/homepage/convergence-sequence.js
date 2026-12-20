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

  // The cards below the animation stay grouped by topic. Only the scroll
  // sequence follows the résumé, including roles that overlap in time.
  const groups = Array.from(document.querySelectorAll('[data-sequence-track]'));
  const tracks = groups.map(group => group.dataset.sequenceTrack);
  const milestones = groups.flatMap(group =>
    Array.from(group.querySelectorAll('[data-sequence-evidence]'), ({ dataset }) => ({
      order: Number(dataset.beatOrder),
      period: dataset.beatPeriod,
      category: group.dataset.sequenceCategory,
      label: dataset.beatLabel,
      title: dataset.beatTitle,
      detail: dataset.beatDetail,
    }))
  ).filter(({ label, title, detail }) => label && title && detail)
    .sort((a, b) => a.order - b.order);
  if (!milestones.length) return;

  // Spread the story evenly over the four arcs. A change in subject should
  // never interrupt a line halfway through its path.
  const chapters = tracks.map((track, index) => ({
    track,
    beats: milestones.splice(0, Math.ceil(milestones.length / (tracks.length - index))),
  }));
  const completedBefore = tracks.map((_, index) => tracks.slice(0, index));
  const beats = chapters.flatMap((chapter, chapterIndex) => chapter.beats.map((beat, beatIndex) => ({
    chapter, chapterIndex, beat, beatIndex,
  })));
  const staticMode = window.matchMedia('(prefers-reduced-motion: reduce), (max-height: 550px)');
  const properties = [
    '--scene-progress', '--intro-opacity', '--chapter-opacity',
    '--proof-opacity', '--hint-opacity', '--marker-opacity',
    '--label-x', '--label-y', '--leader-x', '--leader-y', '--leader-length', '--leader-angle', '--leader-opacity',
  ];
  const viewPadding = 12;
  const labelGap = 11;
  const introEnd = .08;
  const finalStart = .86;
  const drawnAt = .96;
  const clamp = (value, low = 0, high = 1) => Math.min(high, Math.max(low, value));

  let drawing;
  let geometry;
  let sideSpace;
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
    if (chapterKicker) chapterKicker.textContent = beat ? `${beat.category} · ${beat.period}` : '';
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
      const { chapter, beatIndex } = activeBeat;
      const midway = (beatIndex + 0.5) / chapter.beats.length;
      placement = {
        clearance: chapterPanel.getBoundingClientRect().height / 2,
        width: labelBox.width,
        height: labelBox.height,
        above: drawing.markerAt(chapter.track, midway / drawnAt).y < geometry.centerY,
      };
    }

    const { width, height, above } = placement;
    const dx = point.x - geometry.centerX;
    const dy = point.y - geometry.centerY;
    const length = Math.hypot(dx, dy);
    const nx = dx / length;
    const ny = dy / length;
    // Slide the label around the outside of the curve without flipping between
    // compass directions. Allow for the label's full width at shallow angles.
    const offset = labelGap + (Math.abs(nx) * width + Math.abs(ny) * height) / 2;
    const left = clamp(point.x + nx * offset - width / 2, viewPadding, geometry.width - width - viewPadding);
    let top = point.y + ny * offset - height / 2;
    if (sideSpace < width + labelGap + viewPadding) {
      // On narrow screens, keep each label on the same side of the copy
      // until it fades out, even when the dot crosses the horizontal axis.
      const clearance = Math.max(placement.clearance, Math.abs(ny) * geometry.radius);
      top = above
        ? Math.min(point.y, geometry.centerY - clearance) - labelGap - height
        : Math.max(point.y, geometry.centerY + clearance) + labelGap;
    }
    top = clamp(top, viewPadding, geometry.height - height - viewPadding);
    const leaderX = clamp(point.x, left, left + width) - point.x;
    const leaderY = clamp(point.y, top, top + height) - point.y;
    const leaderLength = Math.hypot(leaderX, leaderY);
    section.style.setProperty('--label-x', `${left}px`);
    section.style.setProperty('--label-y', `${top}px`);
    section.style.setProperty('--leader-x', `${point.x}px`);
    section.style.setProperty('--leader-y', `${point.y}px`);
    section.style.setProperty('--leader-opacity', 1 - fade(leaderLength, 40, 72));
    section.style.setProperty('--leader-length', `${leaderLength}px`);
    section.style.setProperty('--leader-angle', `${Math.atan2(leaderY, leaderX)}rad`);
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
      sideSpace = drawing.resize(geometry);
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
      entrance: current?.chapterIndex ? fade(chapterProgress, 0, .06) : 1,
      exit: fade(chapterProgress, drawnAt, 1),
      ringOpacity: fade(progress, finalStart, .89),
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
