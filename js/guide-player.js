import { targetNode } from './guide-canvas.js';
import { el, lerpCam } from './svg.js';
import { locate, span } from './timeline.js';

// Pause on the result while the chapter's own caption and highlights are
// still visible. An exact segment boundary already belongs to the next one.
const LANDED = .82;
export const resultTime = seg => seg.start + seg.dur * LANDED;

export function chapterStop(tl, time, direction) {
  const stops = tl.segs.map(resultTime);
  if (direction < 0) return stops.reverse().find(t => t < time - 30) ?? 0;
  if (time >= tl.total - 1) return stops[0];
  return stops.find(t => t > time + 1) ?? tl.total;
}

// Outlines live outside the camera so their stroke is consistent even when one
// scene zooms in. Measure the actual rendered nodes, including nested transforms.
function bounds(target, svg, camera) {
  const node = targetNode(target, svg);
  if (!node) return null;
  const r = node.getBoundingClientRect();
  if (!r.width || !r.height) return null;
  // A row of prediction dots has very little clearance to the next row.
  const pad = r.width > 5 * r.height ? 2 : 6;
  const x = Math.max(2, (r.left - camera.e) / camera.a - pad);
  const y = Math.max(2, (r.top - camera.f) / camera.d - pad);
  const right = Math.min(758, (r.right - camera.e) / camera.a + pad);
  const bottom = Math.min(898, (r.bottom - camera.f) / camera.d + pad);
  if (right <= x || bottom <= y) return null;
  return { x, y, width: right - x, height: bottom - y };
}

function mark(layer, targets, strength) {
  const svg = layer.ownerSVGElement;
  const camera = svg.getScreenCTM();
  const boxes = camera ? [targets].flat().map(target =>
    bounds(target, svg, camera)).filter(Boolean) : [];
  while (layer.children.length < boxes.length) el('rect', { rx: 9 }, layer);
  for (const [i, node] of Array.from(layer.children).entries()) {
    node.style.display = boxes[i] ? '' : 'none';
    if (boxes[i]) for (const [key, n] of Object.entries(boxes[i])) node.setAttribute(key, n);
  }
  layer.style.opacity = strength;
}

function write(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

// Line up projections even if cache heights differ. Start the classic
// recurrent methods wide enough to see the previous result arrive.
function alignProjections(sc, t, zoom) {
  sc.world.classList.toggle('projecting', zoom > .001);
  if (!zoom) return;
  const focus = { cx: sc.colX(t) + sc.cell / 2, cy: (sc.Y.split + sc.Y.word) / 2, s: 2.25 };
  sc.camera.set(lerpCam(sc.camera.state, focus, zoom));
}

// Close in on the active rows as the comparison settles. Keep the full
// horizontal extent so a distant token is still visible on either side.
function frameResult(svg, targets, amount) {
  const camera = svg.getScreenCTM();
  const boxes = amount && camera ? targets.map(t => bounds(t, svg, camera)).filter(Boolean) : [];
  let top = 0, height = 900;
  if (boxes.length) {
    const lo = Math.min(...boxes.map(b => b.y));
    const hi = Math.max(...boxes.map(b => b.y + b.height));
    const h = Math.min(900, Math.max(490, hi - lo + 94));
    height -= (900 - h) * amount;
    top = Math.min(900 - h, Math.max(0, (lo + hi - h) / 2)) * amount;
  }
  const box = [0, top, 760, height].join(' ');
  if (svg.getAttribute('viewBox') !== box) svg.setAttribute('viewBox', box);
}

export function makePlayer(panels, title, caption, step, canvas) {
  const layers = panels.map(({ svg }) => el('g', { class: 'guide-focus', 'aria-hidden': true }, svg));
  return function render(sides, tl, time, tight = false) {
    const { seg, i, p } = locate(tl, time);
    write(title, seg.title);
    write(step, (i + 1) + ' / ' + tl.segs.length);
    write(caption, seg.caption);

    // Leave time to read the caption before the motion and inspect its result.
    const phase = Math.max(0, Math.min(1, (p - .07) / (LANDED - .07)));
    // The same target value should land at the same point on both number lines.
    const range = sides.every(sc => sc.delta)
      ? Math.max(...sides.map(sc => sc.motion.scales.match)) : undefined;
    const classic = sides.every(sc => sc.spec.group === 'classic');
    // Match the projection close-ups even for different head counts. A
    // guide may replay the write of an earlier token on either side.
    const projecting = chapter => chapter?.views.every(v => v.beat === 'project');
    const bothProject = projecting(seg);
    const leavingSplit = projecting(tl.segs[i - 1]);
    const plots = [];
    const progress = seg.views.map((v, j) => {
      const sc = sides[j];
      const u = v.from + (v.to - v.from) * phase;
      const panel = panels[j];
      write(panel.name, sc.spec.abbr || sc.spec.name);
      write(panel.label, v.label);
      sc.world.style.opacity = 1;
      sc.drawBeat(v.beat, v.t ?? seg.t, u, range);
      if (sc.motion) sc.camera.set(sc.camOverview());
      if (sc.spec.family === 'neurons') {
        // Keep the two windows level and magnify the small attention grid.
        const inspect = seg.views.some(v => v.beat === 'memory');
        const zoom = inspect ? span(p, 0, .2) * (1 - span(p, .84, 1)) : 0;
        sc.world.classList.toggle('window-detail', zoom > .05);
        const { x0, x1 } = sc.boxR;
        const focus = { cx: (x0 + x1) / 2 + 25, cy: sc.MY, s: 1.38 };
        sc.camera.set(lerpCam(sc.camOverview(), focus, zoom));
      }
      if (!classic) {
        const zoom = bothProject ? 1 : leavingSplit && v.beat === 'append' ? 1 - span(p, 0, .23) : 0;
        alignProjections(sc, v.t ?? seg.t, zoom);
      }
      if (classic) {
        sc.camera.set(sc.camOverview());
        alignProjections(sc, seg.t, i === 0 ? span(u, .30, .52) : i === 1 ? 1 - span(p, 0, .18) : 0);
      }
      if (sc.motion) {
        const correction = sc.kind === 'gdn' && v.beat === 'append' && v.to <= .32;
        const plot = ['decay', 'predict', 'recheck', 'loss', 'gradient'].includes(v.beat)
          || (sc.kind === 'titans' && v.beat === 'append');
        // The linear read spans several chapters. Follow the numerator
        // and denominator together, then return as the output flies up.
        const linearRead = sc.kind === 'linear' && v.beat === 'mix';
        const zoom = linearRead ? span(u, .37, .44) * (1 - span(u, .62, .69))
          : correction || plot
            ? span(u, .08, correction ? .13 : .23) * (1 - span(u, .93, .99)) * (1 - span(p, .84, .99))
            : 0;
        plots[j] = correction || plot || zoom > 0;
        sc.world.classList.toggle('detail', zoom >= .14);
        sc.motion.magnify(zoom);
        // On phones the magnified plot can fill the otherwise empty margins.
        // Match its framing to the same easing as the plot itself.
        if (!plots[j]) return u;
        const crop = tight ? span(zoom, .55, 1) : 0;
        const box = [28 * crop, 190 * crop, 760 - 56 * crop, 900 - 320 * crop].join(' ');
        if (panel.svg.getAttribute('viewBox') !== box) panel.svg.setAttribute('viewBox', box);
      }
      return u;
    });
    const endpoints = seg.connection.pick.map((pick, i) => pick(sides[i], progress[i]));
    const slots = canvas.layout();
    seg.views.forEach((v, j) => {
      const layer = layers[j];
      // The scene may have been replaced in this panel since our last draw.
      if (layer.nextSibling) panels[j].svg.appendChild(layer);
      const targets = v.focus?.(sides[j], progress[j]);
      const sc = sides[j];
      if (!plots[j]) {
        const close = tight && !sc.world.classList.contains('window-detail') && v.beat !== 'project';
        const amount = close ? span(p, .52, .80) * (i === tl.segs.length - 1 ? 1 : 1 - span(p, .9, 1)) : 0;
        const heading = v.beat === 'index' ? sc.detailTitle : null;
        frameResult(panels[j].svg, [targets, endpoints[j], heading].flat(), amount);
      }
      mark(layer, targets, .55 + .45 * span(p, 0, .12));
    });
    canvas.draw(seg.connection, endpoints, slots, p);
  };
}
