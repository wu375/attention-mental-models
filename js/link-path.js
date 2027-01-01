// Route one arm of a comparison from a specific component to the common
// label. Swap the axes for a stacked layout. Neither end is a data source.
function arm(box, slot, obstacles, vertical, sign, cx, cy) {
  const size = vertical ? box.h : box.w;
  const across = vertical ? box.w : box.h;
  const u = (vertical ? box.y : box.x) + sign * (size / 2 + 2);
  const v = vertical ? box.x : box.y;
  const end = vertical ? cy : cx;
  const mid = vertical ? cx : cy;
  const edge = vertical ? slot.x : slot.y;
  const far = edge + (vertical ? slot.width : slot.height);
  const turn = sign > 0 ? Math.max(u, end - (vertical ? 14 : 34)) : Math.min(u, end + (vertical ? 14 : 34));
  const pin = (a, b) => vertical ? [b, a] : [a, b];

  // Prefer a direct curve. If it crosses text, try a clear lane beside it.
  // Only use occupied intervals within the span of this arm.
  const blocks = obstacles.filter(r => r.hi > Math.min(u, turn) && r.lo < Math.max(u, turn));
  const low = edge + 5, high = far - 5;
  const lanes = [v, mid, low, high];
  for (const r of blocks) lanes.push(r.top - 4, r.bottom + 4);
  let best = Infinity, lane = v;
  for (const candidate of lanes) {
    if (candidate < low || candidate > high) continue;
    let cost = Math.abs(v - candidate) + Math.abs(mid - candidate) * .35;
    for (const r of blocks) {
      if (cost >= best) break;
      if (r.top <= candidate && r.bottom >= candidate) cost += r.cost;
      if (r.lo <= u && r.hi >= u && r.bottom > Math.min(v, candidate) && r.top < Math.max(v, candidate)) cost += r.cost;
    }
    if (cost < best) { best = cost; lane = candidate; }
  }
  // If the pin sits between two grids, first travel through the gap
  // before turning out to the free lane. Stop short of the next caption.
  const port = v + Math.sign(lane - v) * Math.min(Math.abs(lane - v), across * .4);
  const crossing = blocks.filter(b => b.bottom > Math.min(port, lane) && b.top < Math.max(port, lane));
  const past = b => sign * ((sign > 0 ? b.hi : b.lo) - u);
  const exit = Math.max(0, ...crossing.filter(b => b.lo < u && b.hi > u).map(past));
  let bend = u;
  if (exit && exit + 2.5 < Math.abs(turn - u)) {
    const blocked = crossing.some(b => {
      const near = sign * ((sign > 0 ? b.lo : b.hi) - u);
      return near < exit + 2.5 && past(b) > 0 && (past(b) > exit || b.top < port && b.bottom > port);
    });
    if (!blocked) bend += sign * (exit + 2);
  }
  const [x, y] = pin(u, port);
  const distance = Math.abs(u - end);
  if (distance < 25 || Math.abs(mid - v) < 6 && Math.abs(lane - v) < 4) {
    const half = (u + end) / 2;
    return { x, y, tail: ` C${pin(half, port)} ${pin(half, mid)} ${cx} ${cy}` };
  }
  const r = Math.min(12, distance / 5, Math.abs(turn - bend) / 2);
  const enter = Math.sign(lane - port) * Math.min(r, Math.abs(lane - port));
  const leave = Math.sign(mid - lane) * Math.min(r, Math.abs(mid - lane) / 2);
  const tail = ` L${pin(bend, port)} L${pin(bend, lane - enter)} Q${pin(bend, lane)} ${pin(bend + sign * r, lane)}` +
    ` L${pin(turn - sign * r, lane)} Q${pin(turn, lane)} ${pin(turn, lane + leave)}` +
    ` L${pin(turn, mid - leave)} Q${pin(turn, mid)} ${pin(turn + sign * r, mid)} L${cx} ${cy}`;
  return { x, y, tail };
}

// When several targets sit behind one another, exit at the side of the
// row (or column) first. Each pin stays visible on the way to the junction.
export function routes(boxes, slot, blocks, vertical, sign, cx, cy) {
  const path = box => arm(box, slot, blocks, vertical, sign, cx, cy);
  const simple = box => {
    const { x, y, tail } = path(box);
    return { x, y, d: `M${x} ${y}` + tail };
  };
  if (boxes.length === 1) return boxes.map(simple);
  const range = axis => Math.max(...boxes.map(b => b[axis])) - Math.min(...boxes.map(b => b[axis]));
  const column = range('x') < range('y');
  // Separate slices of one MHA vector are very close. Larger targets that
  // already face the label (e.g. loop caches in portrait) have clear exits.
  if (column !== vertical && range(column ? 'y' : 'x') > 80) return boxes.map(simple);
  // Prefer the open side so a cluster near the bottom or right edge
  // does not push the junction into a heading or out of the viewport.
  const length = column ? slot.width : slot.height;
  const origin = column ? slot.x : slot.y;
  const extent = Math.max(...boxes.map(b => column ? b.x + b.w / 2 : b.y + b.h / 2));
  // The query sits left of the key and value in a projection close-up.
  // Open its fan outwards so the branches don't cross the adjacent key.
  const left = column && extent < origin + length / 2 && extent > origin + 36;
  const direction = column !== vertical ? sign : left || extent + 36 >= origin + length ? -1 : 1;
  const pin = (u, v) => column ? [u, v] : [v, u];
  const points = boxes.map(b => column ? [b.x + direction * (b.w / 2 + 3), b.y]
    : [b.y + direction * (b.h / 2 + 3), b.x]);
  const side = direction * Math.max(...points.map(([u]) => direction * u));
  const end = side + direction * 26;
  const center = points.reduce((sum, [, v]) => sum + v, 0) / points.length;
  const [x, y] = pin(end, center);
  const trunk = path({ x, y, w: 0, h: 0 });
  return points.map(([u, v]) => {
    const [px, py] = pin(u, v);
    const curve = `M${px} ${py} C${pin(side + direction * 14, v)} ${pin(end, v)} ${trunk.x} ${trunk.y}`;
    return { x: px, y: py, d: curve + trunk.tail };
  });
}
