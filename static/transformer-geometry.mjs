// Plot only the dimensions used in the diagram. The model keeps all four.
const mint = '#62edcf', blue = '#79adff', amber = '#f3b86a'
const muted = '#a4b1c2', grid = '#293945', ink = '#edf4fa'
const xy = ([x, y]) => x.toFixed(2) + ' ' + y.toFixed(2)
const pair = (v, n) => '[' + v.map(x => x.toFixed(n)).join(', ') + ']'
const noun = f => f.ids[1] === 1 ? 'team' : 'fans'
const path = (a, b, stroke, style = '') =>
  `<path d="M${xy(a)} L${xy(b)}" fill="none" stroke="${stroke}" ${style}/>`
const label = (x, y, text, fill, size = 15, extra = '') =>
  `<text x="${x}" y="${y}" fill="${fill}" font-size="${size}" ${extra}>${text}</text>`
const svg = (description, drawing) =>
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 270" width="100%" role="img" aria-label="${description}" font-family="system-ui, sans-serif" stroke-linecap="round" fill="none">${drawing}</svg>`

export function embeddingPlot(f, angle = 0.65, elevation = 0.42) {
  const [first, subject, last] = f.X.map(v => v.slice(0, 3))
  // The two noun embeddings in this model differ only in the sign of x1.
  const other = [-subject[0], subject[1], subject[2]]
  const points = [
    { word: 'The', v: first, color: blue },
    { word: noun(f), v: subject, color: mint },
    { word: 'will', v: last, color: amber },
    { word: f.ids[1] === 1 ? 'fans' : 'team', v: other, color: muted, ghost: true }
  ]
  const ca = Math.cos(angle), sa = Math.sin(angle)
  const ce = Math.cos(elevation), se = Math.sin(elevation)
  // Orbit about the middle of the cloud. x2 is vertical, x1 and x3 span the floor.
  function camera([x, height, z]) {
    const y = height - 0.2, u = ca * x + sa * (z - 0.25), w = ca * (z - 0.25) - sa * x
    const depth = ce * w + se * y
    const scale = 1 / (1 - depth / 7)
    return [u * scale, (se * w - ce * y) * scale, depth]
  }
  const floor = -0.75
  const axes = [[1.36, 0, 0], [0, 1.19, 0], [0, 0, 1.34]]
  const extent = [...points.map(p => p.v), ...axes]
  for (const x of [-1.25, 1.25]) {
    for (const z of [-0.75, 1.25]) extent.push([x, floor, z])
  }
  const projected = extent.map(camera)
  const ys = projected.map(p => p[1])
  const top = Math.min(...ys), bottom = Math.max(...ys)
  const scale = Math.min(235 / (bottom - top), 145 / Math.max(...projected.map(p => Math.abs(p[0]))))
  function screen(v) {
    const [u, y, depth] = camera(v)
    return [270 + u * scale, 135 + (y - (top + bottom) / 2) * scale, depth]
  }
  let plot = ''
  for (let i = -5; i <= 5; i++) {
    const x = i / 4
    plot += path(screen([x, floor, -0.75]), screen([x, floor, 1.25]), grid)
  }
  for (let i = -3; i <= 5; i++) {
    const z = i / 4
    plot += path(screen([-1.25, floor, z]), screen([1.25, floor, z]), grid)
  }
  const origin = screen([0, 0, 0])
  for (const p of points) p.at = screen(p.v)
  // Reserve a clear label position when projected axes approach each other or a dot.
  const taken = points.map(p => p.at)
  axes.forEach((v, i) => {
    const end = screen(v)
    plot += path(origin, end, '#667c92', 'stroke-width="1.4"')
    const direction = Math.atan2(end[1] - origin[1], end[0] - origin[0])
    for (let attempt = 0; attempt < 48; attempt++) {
      const turn = direction + (attempt % 12) * Math.PI / 6
      const radius = 16 + 10 * Math.floor(attempt / 12)
      const x = end[0] + radius * Math.cos(turn)
      const y = end[1] + radius * Math.sin(turn)
      if (x < 139 || x > 401 || y < 12 || y > 257) continue
      if (taken.some(([a, b]) => Math.hypot(x - a, y - b) < 23)) continue
      if (radius > 16) plot += path(end, [x, y], muted, 'stroke-dasharray="2 3"')
      taken.push([x, y])
      plot += label(x, y + 5, 'x' + (i + 1), muted, 15,
        'text-anchor="middle" paint-order="stroke" stroke="#10151f" stroke-width="4"')
      break
    }
  })
  plot += path(points[1].at, points[3].at, muted, 'opacity=".45" stroke-dasharray="4 5"')
  for (const p of points) {
    const base = screen([p.v[0], floor, p.v[2]])
    plot += path(base, p.at, p.color, 'opacity=".5" stroke-dasharray="2 4"')
  }
  // Keep numeric callouts on the nearest side, with a gap even at steep angles.
  for (const left of [true, false]) {
    const group = points.filter(p => (p.at[0] < 270) === left).sort((a,b) => a.at[1] - b.at[1])
    let next = 30
    group.forEach((p, i) => {
      const y = Math.min(240 - (group.length - i - 1) * 54, Math.max(p.at[1], next))
      next = y + 54
      const x = left ? 12 : 528
      const align = left ? 'text-anchor="start"' : 'text-anchor="end"'
      const anchor = left ? 109 : 431
      const elbow = left ? 131 : 409
      plot += `<path d="M${xy(p.at)} L${elbow} ${y-9} H${anchor}" stroke="${p.color}" opacity=".65" ${p.ghost ? 'stroke-dasharray="3 4"' : ''}/>`
      plot += label(x, y - 3, p.word + (p.ghost ? ' (alt)' : ''), p.color, 19, align + ' font-weight="600"')
      plot += label(x, y + 17, pair(p.v, 1), p.ghost ? muted : ink, 15, align + ' font-variant-numeric="tabular-nums"')
    })
  }
  for (const p of [...points].sort((a,b) => a.at[2] - b.at[2])) {
    const [x, y] = p.at
    plot += `<circle cx="${x}" cy="${y}" r="11" fill="${p.color}" opacity=".12"/>
      <circle cx="${x}" cy="${y}" r="6" fill="${p.ghost ? '#10151f' : p.color}" stroke="${p.ghost ? p.color : '#10151f'}" stroke-width="2" ${p.ghost ? 'stroke-dasharray="3 3"' : ''}/>`
  }
  return svg('First three embedding coordinates. ' + points.map(p =>
    (p.ghost ? 'Alternate ' : '') + p.word + ' ' + pair(p.v, 1)).join('. '), plot)
}

export function rotationPlot(f, fraction = 1) {
  const t = Math.max(0, Math.min(1, fraction))
  const cx = 137, cy = 135, unit = 52
  const screen = ([x,y]) => [cx + unit*x, cy - unit*y]
  const vectors = [
    { title: 'Query · will', color: mint, v: f.Q[2], turn: 2*t },
    { title: 'Key · ' + noun(f), color: blue, v: f.K[1], turn: t }
  ]
  let plot = ''
  for (const r of [1, 2]) {
    plot += `<circle cx="${cx}" cy="${cy}" r="${unit*r}" stroke="${grid}"/>`
  }
  plot += path([18,cy], [256,cy], '#536376') + path([cx,16], [cx,254], '#536376')
  plot += label(240, cy+20, 'x1', muted) + label(cx+10, 23, 'x2', muted)
  for (const [i, item] of vectors.entries()) {
    const { v: [x, y], turn, title, color } = item
    const start = screen([x,y])
    const radius = Math.hypot(x,y) * unit
    const c = Math.cos(turn), s = Math.sin(turn)
    const rotated = [x*c - y*s, x*s + y*c]
    const end = screen(rotated)
    const a = Math.atan2(end[1] - cy, end[0] - cx)
    const barb = offset => [end[0] - 11*Math.cos(a + offset), end[1] - 11*Math.sin(a + offset)]
    plot += path([cx,cy], start, color, 'stroke-width="2" stroke-dasharray="4 5" opacity=".6"')
    plot += `<path d="M${xy(start)} A${radius} ${radius} 0 0 0 ${xy(end)}" stroke="${color}" stroke-width="2" opacity=".7"/>`
    plot += path([cx,cy], end, color, 'stroke-width="3"')
    plot += `<path d="M${xy(barb(.47))} L${xy(end)} L${xy(barb(-.47))} Z" fill="${color}"/>`
    const row = 54 + 94*i
    plot += label(290, row, title, color, 18, 'font-weight="600"')
    plot += label(527, row, '+' + turn.toFixed(2) + ' rad', muted, 15, 'text-anchor="end"')
    plot += label(290, row+30, pair(rotated, 3), ink, 19, 'font-family="monospace"')
    item.output = pair(rotated, 3)
  }
  plot += `<circle cx="${cx}" cy="${cy}" r="4" fill="${ink}"/>`
  plot += path([291,226],[320,226],muted,'stroke-dasharray="4 4" stroke-width="2"')
  plot += label(329, 231, 'Original direction', muted, 16)
  return svg(vectors.map(item => item.title + ' rotated by ' + item.turn.toFixed(2)
    + ' radians to ' + item.output).join('. '), plot)
}
