(() => {
  const track = document.querySelector('[data-case-fan]');
  const stage = track?.querySelector('[data-case-fan-stage]');
  if (!stage || !window.CSS?.supports('position', 'sticky')) return;

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const viewport = window.visualViewport;
  let pending = null;
  let needsMeasurement = true;
  let startOffset = 0;
  let travel = 0;
  let lastProgress = null;

  function reset() {
    track.removeAttribute('data-case-fan-active');
    track.style.removeProperty('--case-fan-progress');
    travel = 0;
    lastProgress = null;
  }

  function measure() {
    if (reducedMotion.matches) {
      reset();
      return;
    }

    // Read the actual sticky layout and roll it back before paint if it cannot fit.
    track.setAttribute('data-case-fan-active', '');
    const pinnedTop = parseFloat(getComputedStyle(stage).top);
    const stageHeight = stage.offsetHeight;
    const { paddingTop, paddingBottom } = getComputedStyle(track);
    const beforeStage = parseFloat(paddingTop);
    const afterStage = parseFloat(paddingBottom);
    const viewportHeight = Math.min(document.documentElement.clientHeight, viewport?.height ?? Infinity);
    startOffset = pinnedTop - track.clientTop - beforeStage;
    travel = track.clientHeight - beforeStage - afterStage - stageHeight;

    const fits = stageHeight > 0 && stageHeight + pinnedTop + 12 <= viewportHeight;
    if (!Number.isFinite(pinnedTop) || !fits || !(travel > 0)) reset();
  }

  function render() {
    pending = null;
    if (needsMeasurement) {
      needsMeasurement = false;
      measure();
    }
    if (!travel) return;

    const progress = Math.min(1, Math.max(0, (startOffset - track.getBoundingClientRect().top) / travel));
    const rounded = Math.round(progress * 10000) / 10000;
    if (rounded === lastProgress) return;
    lastProgress = rounded;
    track.style.setProperty('--case-fan-progress', String(rounded));
  }

  function schedule() {
    if (pending === null) pending = window.requestAnimationFrame(render);
  }

  function remeasure() {
    needsMeasurement = true;
    schedule();
  }

  render();
  window.addEventListener('scroll', schedule, { passive: true });
  window.addEventListener('resize', remeasure, { passive: true });
  window.addEventListener('pageshow', remeasure);
  viewport?.addEventListener('resize', remeasure, { passive: true });
  reducedMotion.addEventListener('change', remeasure);
  if (window.ResizeObserver) new ResizeObserver(remeasure).observe(stage);
})();
