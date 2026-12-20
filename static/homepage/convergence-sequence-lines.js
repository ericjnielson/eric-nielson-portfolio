(() => {
  const quarter = Math.PI / 2;
  const turn = Math.PI * 2;
  const samples = 72;

  // Each angle is the start of the strand's final quarter, in screen coordinates.
  const strands = [
    // The opening strand starts above the intro headline and lands at the upper left.
    { id: 'education', angle: Math.PI, entry: quarter, tint: '152, 190, 255' },
    { id: 'work', angle: Math.PI + quarter, tint: '207, 179, 255' },
    { id: 'leadership', angle: turn, tint: '139, 222, 208' },
    { id: 'teaching', angle: turn + quarter, tint: '247, 201, 151' },
  ];

  const clamp = (value) => Math.max(0, Math.min(1, value));
  const mix = (start, end, amount) => start + (end - start) * amount;

  function ease(value) {
    const amount = clamp(value);
    return amount * amount * (3 - 2 * amount);
  }

  // Trace a single spiral. Its two radii reach the ring with zero slope,
  // so the last quarter follows the circle without a corner at the join.
  function strandPoint(geometry, strand, offset) {
    const { centerX, centerY, radius, outerX, outerY } = geometry;
    const remaining = clamp((turn - offset) / (turn - (strand.entry ?? 0))) ** 2;
    const angle = strand.angle + offset;
    return {
      x: centerX + mix(radius, outerX, remaining) * Math.cos(angle),
      y: mix(centerY, geometry.height / 2, remaining) + mix(radius, outerY, remaining) * Math.sin(angle),
    };
  }

  function ringPoint(geometry, angle) {
    return {
      x: geometry.centerX + geometry.radius * Math.cos(angle),
      y: geometry.centerY + geometry.radius * Math.sin(angle),
    };
  }

  window.createConvergenceDrawing = (canvas) => {
    const context = canvas.getContext('2d');
    if (!context) return null;

    let geometry;

    function resize(next) {
      if (next.width <= 0 || next.height <= 0 || next.radius <= 0) {
        geometry = null;
        return;
      }

      const pixelRatio = Math.min(2, Math.max(1, next.pixelRatio || 1));
      // Bound the whole spiral once, so individual points never hit a viewport edge.
      const reachX = Math.min(next.centerX, next.width - next.centerX);
      const reachY = next.height / 2;
      // Leave room for a 175px label and its connector where the screen allows it.
      const horizontalLimit = Math.max(next.radius * 1.4, reachX - 200);
      const outerX = Math.min(reachX * 0.9, reachY * 1.25, next.radius * 2.4, horizontalLimit);
      const outerY = Math.min(reachY * 0.86, reachY - 48, reachX * 1.55, next.radius * 2.2);
      geometry = { ...next, pixelRatio, outerX, outerY };
      const pixelWidth = Math.round(next.width * pixelRatio);
      const pixelHeight = Math.round(next.height * pixelRatio);

      if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
        canvas.width = pixelWidth;
        canvas.height = pixelHeight;
      }
      context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
      return reachX - outerX;
    }

    function strandGradient(strand, source, terminal, progress) {
      const tint = strand.tint;
      const gradient = context.createLinearGradient(source.x, source.y, terminal.x, terminal.y);
      gradient.addColorStop(0, `rgba(${tint}, ${mix(0.28, 0.93, ease((progress - 0.71) / 0.29))})`);
      gradient.addColorStop(0.58, `rgba(${tint}, 0.84)`);
      gradient.addColorStop(1, `rgb(${tint})`);
      return gradient;
    }

    function drawMarker(strand, point, settled = 1) {
      context.save();
      context.fillStyle = `rgb(${strand.tint})`;
      context.shadowColor = `rgba(${strand.tint}, 0.48)`;
      context.shadowBlur = mix(13, 8, settled) * geometry.pixelRatio;
      context.beginPath();
      context.arc(point.x, point.y, mix(3.65, 3.1, settled), 0, turn);
      context.fill();
      context.restore();
      return point;
    }

    function positions({ entry = 0 }, progress) {
      // The marker drifts to the midpoint independently of the tip's speed.
      const travel = ease(progress);
      const openingArc = 0.5;
      const tip = mix(entry + openingArc, turn + quarter, travel);
      const tail = tip - mix(openingArc, quarter, ease(travel / 0.45));
      const settle = ease((travel - 0.35) / 0.6);
      return { tail, tip, settle, marker: tip - settle * quarter / 2 };
    }

    function markerAt(track, progress) {
      const strand = strands.find(({ id }) => id === track);
      return strandPoint(geometry, strand, positions(strand, progress).marker);
    }

    function drawActive(strand, progress) {
      const { tail, tip, marker, settle } = positions(strand, progress);
      const source = strandPoint(geometry, strand, tail);
      const terminal = strandPoint(geometry, strand, tip);
      context.save();
      context.strokeStyle = strandGradient(strand, source, terminal, progress);
      context.lineCap = 'round';
      context.lineJoin = 'round';
      context.lineWidth = mix(1.7, 2.25, ease(progress));
      context.shadowColor = `rgba(${strand.tint}, 0.48)`;
      context.shadowBlur = 9 * geometry.pixelRatio;
      context.beginPath();
      context.moveTo(source.x, source.y);
      for (let index = 1; index <= samples; index++) {
        const point = strandPoint(geometry, strand, mix(tail, tip, index / samples));
        context.lineTo(point.x, point.y);
      }
      context.stroke();
      context.restore();

      return drawMarker(strand, strandPoint(geometry, strand, marker), settle);
    }

    function drawQuarter(strand, emphasis = 0) {
      const { centerX, centerY, radius, pixelRatio } = geometry;
      const end = strand.angle + quarter;
      context.save();
      context.globalAlpha = mix(0.24, 1, emphasis);
      context.strokeStyle = strandGradient(strand, ringPoint(geometry, strand.angle), ringPoint(geometry, end), 1);
      context.lineCap = 'round';
      context.lineWidth = mix(1.5, 2.25, emphasis);
      context.shadowColor = `rgba(${strand.tint}, 0.48)`;
      context.shadowBlur = 9 * pixelRatio * emphasis;
      context.beginPath();
      context.arc(centerX, centerY, radius, strand.angle, end);
      context.stroke();
      context.restore();
    }

    function drawCircle(opacity) {
      const { centerX, centerY, radius, pixelRatio } = geometry;
      let color = '#d2dfff';
      if (typeof context.createConicGradient === 'function') {
        color = context.createConicGradient(Math.PI, centerX, centerY);
        color.addColorStop(0, '#d3c8df');
        strands.forEach((strand, index) => {
          color.addColorStop((index + 0.5) / strands.length, `rgb(${strand.tint})`);
        });
        color.addColorStop(1, '#d3c8df');
      }

      context.save();
      context.globalAlpha = opacity;
      context.strokeStyle = color;
      context.lineWidth = 1.8;
      context.shadowColor = 'rgba(169, 190, 255, 0.55)';
      context.shadowBlur = 12 * pixelRatio;
      context.beginPath();
      context.arc(centerX, centerY, radius, 0, turn);
      context.stroke();
      context.restore();
    }

    function draw({
      activeTrack, activeProgress = 0, completedTracks = [], finished = false,
      entrance = 1, exit = 0, ringOpacity = 1,
    } = {}) {
      if (!geometry) return null;
      context.clearRect(0, 0, geometry.width, geometry.height);
      if (finished) {
        if (ringOpacity < 1) strands.forEach(strand => drawQuarter(strand, 1 - ringOpacity));
        drawCircle(ringOpacity);
        return null;
      }

      const completed = new Set(completedTracks);
      const active = strands.find((strand) => strand.id === activeTrack);

      // As the last strand lands, light up the other quarters alongside it.
      const last = completed.size === strands.length - 1;
      for (const strand of strands) {
        if (strand !== active && completed.has(strand.id)) drawQuarter(strand, last ? exit : 0);
      }
      if (!active) return null;
      if (activeProgress >= 1) {
        drawQuarter(active, last ? 1 : 1 - exit);
        const marker = ringPoint(geometry, active.angle + quarter / 2);
        context.save();
        context.globalAlpha = 1 - exit;
        drawMarker(active, marker);
        context.restore();
        return marker;
      }

      context.save();
      context.globalAlpha = entrance;
      const marker = drawActive(active, clamp(activeProgress));
      context.restore();
      return marker;
    }

    return { resize, draw, markerAt };
  };
})();
