import { routes } from './link-path.js';
import { el } from './svg.js';
import { clamp } from './math.js';
import { span } from './timeline.js';

function attrs(node, values) {
  for (const [key, value] of Object.entries(values)) {
    if (node.getAttribute(key) !== String(value)) node.setAttribute(key, value);
  }
}

// Each side keeps its own camera, SVG event handlers and zoom scroll position.
// Mount both live stages inside a single drawing surface during the lesson.
// The frames continue to participate in HTML layout, including wrapped headers.
export function guideCanvas(canvas, panels, redraw) {
  const views = panels.map(({ svg }) => {
    const frame = svg.parentElement;
    const surface = document.createElement('div');
    surface.dataset.stage = svg.id;
    const viewport = el('svg', { class: 'viewport', overflow: 'hidden' }, canvas);
    frame.addEventListener('scroll', () => {
      if (viewport.contains(svg)) redraw();
    });
    return { svg, frame, surface, viewport };
  });
  const group = el('g', { class: 'guide-link', 'aria-hidden': true }, canvas);
  const paths = el('g', {}, group);
  const paper = el('rect', { class: 'paper', rx: 4 }, group);
  const label = el('text', {}, group);
  const branches = [];
  let active = false;
  let endpoints;

  // Fit and Zoom change the scroll surfaces before the SVG is measured.
  // Pan once after layout, using the live anchors even if initially off screen.
  function centerLinks() {
    if (!active || !endpoints) return;
    views.forEach(({ svg, frame }, i) => {
      const bounds = [endpoints[i]].flat().map(t => targetNode(t, svg)?.getBoundingClientRect())
        .filter(r => r?.width && r.height);
      if (!bounds.length) return;
      const r = frame.getBoundingClientRect();
      const edge = (key, fn) => fn(...bounds.map(b => b[key]));
      frame.scrollLeft += (edge('left', Math.min) + edge('right', Math.max) - r.left - r.right) / 2;
      frame.scrollTop += (edge('top', Math.min) + edge('bottom', Math.max) - r.top - r.bottom) / 2;
    });
  }

  function mount(on) {
    if (on === active) return;
    active = on;
    for (const { svg, frame, surface, viewport } of views) {
      const source = on ? svg : surface;
      const dest = on ? surface : svg;
      dest.style.cssText = source.style.cssText;
      source.style.cssText = '';
      frame.replaceChildren(dest);
      if (on) viewport.appendChild(svg);
      else for (const name of ['x', 'y', 'width', 'height']) svg.removeAttribute(name);
    }
  }

  function layout() {
    const root = canvas.getBoundingClientRect();
    return views.map(({ svg, frame, surface, viewport }) => {
      const r = frame.getBoundingClientRect();
      const x = r.left - root.left, y = r.top - root.top;
      const width = r.width, height = r.height;
      attrs(viewport, { x, y, width, height });
      attrs(svg, { x: -frame.scrollLeft, y: -frame.scrollTop,
        width: Math.max(width, surface.offsetWidth), height: Math.max(height, surface.offsetHeight) });
      return { x, y, width, height, root, svg };
    });
  }

  // A relationship has no direction of data flow. Grow the paths from both
  // ends toward a shared label, with separate pins for a many-to-one mapping.
  function draw(connection, targets, slots, p) {
    endpoints = targets;
    const [a, b] = slots;
    const vertical = b.y >= a.y + a.height - 1;
    const boxes = targets.map((list, i) => [list].flat()
      .map(item => visibleBox(item, slots[i])).filter(Boolean));
    if (boxes.some(list => !list.length)) {
      group.style.display = 'none';
      return;
    }
    group.style.display = '';
    if (group.dataset.kind !== connection.kind) group.dataset.kind = connection.kind;
    const along = vertical ? 'x' : 'y';
    const gap = vertical ? b.y - (a.y + a.height) : b.x - (a.x + a.width);
    const middle = vertical ? b.y - gap / 2 : b.x - gap / 2;
    const average = boxes.map(list => list.reduce((sum, box) => sum + box[along], 0) / list.length);
    const pos = (average[0] + average[1]) / 2;
    const length = vertical ? a.width : a.height;
    const start = vertical ? a.x : a.y;
    const lines = wrap(label, connection.label, vertical ? length - 20 : gap - 5);
    const font = parseFloat(getComputedStyle(label).fontSize);
    const lineHeight = font * 1.15;
    const w = Math.max(...lines.map(t => t.getComputedTextLength())) + 10;
    const h = lines.length * lineHeight + 4;
    const padding = (vertical ? w : h) / 2 + 5;
    const center = clamp(pos, start + padding, start + length - padding);
    const cx = vertical ? center : middle, cy = vertical ? middle : center;
    lines.forEach((t, i) => attrs(t, { x: cx, y: cy + (i - (lines.length - 1) / 2) * lineHeight + font * .32 }));
    attrs(paper, { x: cx - w / 2, y: cy - h / 2, width: w, height: h });

    let count = 0;
    const reveal = span(p, .08, .44);
    for (const [i, list] of boxes.entries()) {
      const blocks = obstacles(slots[i], vertical);
      for (const { x, y, d } of routes(list, slots[i], blocks, vertical, i ? -1 : 1, cx, cy)) {
        if (count === branches.length) branches.push(branch(paths));
        const { g, under, line, point } = branches[count++];
        g.style.display = '';
        for (const path of [under, line]) attrs(path, { d, 'stroke-dashoffset': 1 - reveal });
        attrs(point, { cx: x, cy: y });
      }
    }
    for (let i = count; i < branches.length; i++) branches[i].g.style.display = 'none';
    group.style.opacity = span(p, .04, .16);
    label.style.opacity = paper.style.opacity = span(p, .26, .45);
  }
  return { mount, layout, draw, centerLinks };
}

function branch(parent) {
  const g = el('g', {}, parent);
  const path = cls => el('path', { class: cls, pathLength: 1, 'stroke-dasharray': '1 1' }, g);
  return { g, under: path('under'), line: path('line'), point: el('circle', { r: 3.6, class: 'point' }, g) };
}

// A nearly zero attention weight is encoded by a very pale chip. Its
// position still matters, especially when compared with a large weight.
export function targetNode(target, svg) {
  const node = target?.bg ?? target?.g ?? target;
  if (!node || !svg.contains(node)) return null;
  // The background of a vector fades independently of its cells.
  for (let e = target.g ?? node; e && e !== svg; e = e.parentNode) {
    const threshold = e.classList.contains('chip') ? .01 : .1;
    if (e.style.display === 'none' || (e.style.opacity && +e.style.opacity < threshold)) return null;
  }
  return getComputedStyle(node).visibility === 'hidden' ? null : node;
}

function visibleBox(target, slot) {
  const node = targetNode(target, slot.svg);
  if (!node) return null;
  const r = node.getBoundingClientRect();
  const x = Math.max(slot.x, r.left - slot.root.left);
  const y = Math.max(slot.y, r.top - slot.root.top);
  const w = Math.min(slot.x + slot.width, r.right - slot.root.left) - x;
  const h = Math.min(slot.y + slot.height, r.bottom - slot.root.top) - y;
  if (w <= 0 || h <= 0) return null;
  return { x: x + w / 2, y: y + h / 2, w, h };
}

function obstacles(slot, vertical) {
  const items = [];
  const layer = slot.svg.querySelector('.detail .write-motion-layer') || slot.svg;
  for (const node of layer.querySelectorAll('text, .wm-callout, .wm-equation, .vec > .bg, .grid')) {
    const b = visibleBox(node, slot);
    if (!b) continue;
    const x = vertical ? b.y : b.x, y = vertical ? b.x : b.y;
    const dx = (vertical ? b.h : b.w) / 2 + 1, dy = (vertical ? b.w : b.h) / 2 + 2;
    items.push({ lo: x - dx, hi: x + dx, top: y - dy, bottom: y + dy,
      cost: node.matches('text, .wm-callout, .wm-equation') ? 320 : 58 });
  }
  return items;
}

function wrap(node, text, width) {
  const key = text + '/' + width + '/' + getComputedStyle(node).fontSize;
  if (node.dataset.key !== key) {
    node.dataset.key = key;
    node.replaceChildren();
    let line = el('tspan', {}, node);
    for (const word of text.split(' ')) {
      const before = line.textContent;
      line.textContent = before ? before + ' ' + word : word;
      if (before && line.getComputedTextLength() > width) {
        line.textContent = before;
        line = el('tspan', {}, node);
        line.textContent = word;
      }
    }
  }
  return Array.from(node.children);
}
