(() => {
  const quarter = Math.PI / 2;
  const turn = Math.PI * 2;
  const samples = 72;

  // Each angle is the start of the strand's final quarter, in screen coordinates.
  const strands = [
    { id: 'education', side: -1, vertical: -1, angle: Math.PI, tint: '152, 190, 255', tip: 0.25, entryHeight: 0.77 },
    { id: 'work', side: 1, vertical: -1, angle: Math.PI + quarter, tint: '207, 179, 255', tip: 0.24, entryHeight: 0.6 },
    { id: 'leadership', side: 1, vertical: 1, angle: turn, tint: '139, 222, 208', tip: 0.28, entryHeight: 0.71 },
    { id: 'teaching', side: -1, vertical: 1, angle: turn + quarter, tint: '247, 201, 151', tip: 0.24, entryHeight: 0.63 },
  ];

  const clamp = (value) => Math.max(0, Math.min(1, value));
  const mix = (start, end, amount) => start + (end - start) * amount;

  function ease(value) {
    const amount = clamp(value);
    return amount * amount * (3 - 2 * amount);
  }

  function rayLimit(geometry, x, y) {
    const { width, height, centerX, centerY } = geometry;
    const horizontalReach = x < 0 ? centerX : width - centerX;
    const verticalReach = y < 0 ? centerY : height - centerY;
    return Math.min((horizontalReach - 8) / Math.abs(x), (verticalReach - 8) / Math.abs(y));
  }

  function entryFrame(strand, geometry) {
    const { width, height, centerX, centerY } = geometry;
    const horizontalReach = strand.side < 0 ? centerX : width - centerX;
    const verticalReach = strand.vertical < 0 ? centerY : height - centerY;
    const tip = width < 620 ? Math.max(strand.tip, 0.34) : strand.tip;
    const x = strand.side * horizontalReach * tip;
    const y = strand.vertical * verticalReach * strand.entryHeight;
    const initialAngle = Math.atan2(y, x);
    const angle = initialAngle + Math.ceil((strand.angle - initialAngle) / turn) * turn;
    const limit = rayLimit(geometry, Math.cos(angle), Math.sin(angle));

    return { angle, ratio: Math.hypot(x, y) / limit };
  }

  function orbitFrame(strand, geometry, progress) {
    const { width, height, centerX, centerY, radius } = geometry;
    const remaining = (1 - progress) ** 1.45;
    const horizontalLimit = Math.min(centerX, width - centerX);
    const verticalLimit = Math.min(centerY, height - centerY);
    const radiusX = mix(radius, Math.max(radius, horizontalLimit * 0.89), remaining);
    const radiusY = mix(radius, Math.max(radius, verticalLimit * 0.88), remaining);
    const trail = radius * remaining * mix(0.34, 0.78, Math.sin(Math.PI * progress));
    const entry = entryFrame(strand, geometry);
    const finalMarkerAngle = strand.angle + quarter / 2 + turn;
    const sweep = (finalMarkerAngle - entry.angle) * progress ** 1.25;
    const openingArc = Math.min(quarter * 1.17, entry.angle - strand.angle + 0.08 + sweep * 0.75);

    // Sweep the marker in screen angles so the entry and the final handoff both move forward.
    return {
      blend: ease((progress - 0.02) / 0.23),
      entryRatio: entry.ratio,
      markerAngle: entry.angle + sweep,
      markerCursor: mix(1, 0.5, ease((progress - 0.91) / 0.09)),
      arc: mix(openingArc, quarter, ease((progress - 0.59) / 0.41)),
      radiusX,
      radiusY,
      trailX: Math.min(trail, Math.max(0, horizontalLimit + 16 - radiusX)),
      trailY: Math.min(trail, Math.max(0, verticalLimit - 6 - radiusY)),
    };
  }

  function strandPoint(geometry, frame, cursor) {
    const tail = (1 - cursor) ** 1.15;
    const angle = frame.markerAngle + frame.arc * (cursor - frame.markerCursor);
    const x = Math.cos(angle);
    const y = Math.sin(angle);
    const radiusX = frame.radiusX + tail * frame.trailX;
    const radiusY = frame.radiusY + tail * frame.trailY;
    const orbitDistance = 1 / Math.hypot(x / radiusX, y / radiusY);
    const limit = rayLimit(geometry, x, y);
    const entryDistance = limit * mix(1, frame.entryRatio, cursor);
    const distance = Math.min(limit, mix(entryDistance, orbitDistance, frame.blend));

    return { x: geometry.centerX + distance * x, y: geometry.centerY + distance * y };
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
      geometry = { ...next, pixelRatio };
      const pixelWidth = Math.round(next.width * pixelRatio);
      const pixelHeight = Math.round(next.height * pixelRatio);

      if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
        canvas.width = pixelWidth;
        canvas.height = pixelHeight;
      }
      context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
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

    function drawActive(strand, progress) {
      if (progress === 1) return drawQuarter(strand, true);

      const frame = orbitFrame(strand, geometry, progress);
      const source = strandPoint(geometry, frame, 0);
      const terminal = strandPoint(geometry, frame, 1);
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
        const point = strandPoint(geometry, frame, index / samples);
        context.lineTo(point.x, point.y);
      }
      context.stroke();
      context.restore();

      const settle = ease((progress - 0.91) / 0.09);
      const marker = strandPoint(geometry, frame, frame.markerCursor);
      return drawMarker(strand, marker, settle);
    }

    function drawQuarter(strand, active) {
      const { centerX, centerY, radius, pixelRatio } = geometry;
      const end = strand.angle + quarter;
      context.save();
      context.globalAlpha = active ? 1 : 0.24;
      context.strokeStyle = strandGradient(strand, ringPoint(geometry, strand.angle), ringPoint(geometry, end), 1);
      context.lineCap = 'round';
      context.lineWidth = active ? 2.25 : 1.5;
      context.shadowColor = `rgba(${strand.tint}, 0.48)`;
      context.shadowBlur = active ? 9 * pixelRatio : 0;
      context.beginPath();
      context.arc(centerX, centerY, radius, strand.angle, end);
      context.stroke();
      context.restore();
      return active ? drawMarker(strand, ringPoint(geometry, strand.angle + quarter / 2)) : null;
    }

    function drawCircle() {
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
      context.strokeStyle = color;
      context.lineWidth = 1.8;
      context.shadowColor = 'rgba(169, 190, 255, 0.55)';
      context.shadowBlur = 12 * pixelRatio;
      context.beginPath();
      context.arc(centerX, centerY, radius, 0, turn);
      context.stroke();
      context.restore();
    }

    function draw({ activeTrack, activeProgress = 0, completedTracks = [], finished = false } = {}) {
      if (!geometry) return null;
      context.clearRect(0, 0, geometry.width, geometry.height);
      if (finished) {
        drawCircle();
        return null;
      }

      const completed = new Set(completedTracks);
      const active = strands.find((strand) => strand.id === activeTrack);

      for (const strand of strands) {
        if (strand !== active && completed.has(strand.id)) drawQuarter(strand, false);
      }
      return active ? drawActive(active, clamp(activeProgress)) : null;
    }

    return { resize, draw };
  };
})();
