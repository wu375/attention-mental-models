// Keep the playback clock and model data intact when the device rotates.
const $ = id => document.getElementById(id);
const compact = window.matchMedia('(max-width: 1000px), (max-height: 620px), (pointer: coarse) and (max-width: 1366px)');
const body = document.body;
const frames = [...document.querySelectorAll('.frame')];
const methods = $('methods'), gallery = $('gallery'), zoom = $('zoom');
let desktopGallery = true;
let enlarged = false;

// The existing narrow scene lays out the banks and tokens for a 760-unit stage.
// Landscape has room for the wide scene, including its explanatory callouts.
export function soloWidth() {
  return compact.matches && innerHeight >= innerWidth ? 760 : 1200;
}

// The intro zooms in further than the overview. SVG text has no automatic
// wrapping, so break long titles above the baseline and subtitles below it.
export function fitIntro(scene) {
  if (scene.W !== 760 || scene.title.dataset.wrapped) return;
  const available = (scene.W - 42) / (scene.camIntro().s * 1.08);
  for (const text of scene.title.querySelectorAll('.title-main, .title-sub')) {
    const title = text.classList.contains('title-main');
    const size = title ? 30 : 18;
    text.style.fontSize = size + 'px';
    if (text.getComputedTextLength() <= available) continue;
    const lines = [];
    let line = '';
    for (const word of text.textContent.split(' ')) {
      text.textContent = line ? line + ' ' + word : word;
      if (line && text.getComputedTextLength() > available) {
        lines.push(line);
        line = word;
      } else line = text.textContent;
    }
    lines.push(line);
    text.replaceChildren();
    lines.forEach((content, i) => {
      const span = document.createElementNS(text.namespaceURI, 'tspan');
      span.setAttribute('x', text.getAttribute('x'));
      const row = title ? i + 1 - lines.length : i;
      span.setAttribute('y', Number(text.getAttribute('y')) + row * size * 1.15);
      span.textContent = content;
      text.appendChild(span);
    });
  }
  scene.title.dataset.wrapped = '1';
}

// A portrait screen is taller than a single diagram. Trim the empty sides
// of the finished overview, keeping every label, link and vector in view.
// During motion, restore the full camera path so incoming vectors have room.
export function fitOverview(scene, overview) {
  if (scene.W !== 760) return;
  const svg = $('stage');
  if (!overview) {
    if (svg.viewBox.baseVal.width !== scene.W) svg.setAttribute('viewBox', '0 0 760 900');
    return;
  }
  const box = scene.world.getBBox();
  const { cx, s } = scene.camera.state;
  const x = scene.W / 2 + (box.x - cx) * s;
  const margin = 16;
  const width = box.width * s + margin * 2;
  svg.setAttribute('viewBox', [x - margin, 0, width, scene.H].join(' '));
}

export function tightenPlots() {
  return compact.matches && !enlarged;
}

export function drawerOpen() {
  return compact.matches && !gallery.hidden;
}

function setGallery(open) {
  const drawer = open && compact.matches;
  if (!compact.matches) desktopGallery = open;
  gallery.hidden = !open;
  body.classList.toggle('gallery-hidden', !open);
  $('shade').hidden = !drawer;
  methods.setAttribute('aria-expanded', String(open));
  methods.title = open ? 'Hide methods' : 'Show methods';
  methods.setAttribute('aria-label', methods.title);
  $('tip').hidden = true;
  // Keep background controls out of the tab order while the drawer is open.
  for (const node of [$('solo'), $('compare'), ...$('bar').children]) {
    if (node !== methods) node.inert = drawer;
  }
  if (open) gallery.querySelector('.nav-item.on')?.scrollIntoView({ block: 'nearest' });
}

export function closeDrawer() {
  if (!drawerOpen()) return;
  setGallery(false);
  methods.focus({ preventScroll: true });
}

function arrange() {
  body.classList.toggle('mobile-layout', compact.matches);
  if (compact.matches) $('sentenceField').appendChild($('sentence'));
  else $('bar').insertBefore($('sentence'), $('scrub'));
  setGallery(compact.matches ? false : desktopGallery);
}

// Enlarge the SVG itself so labels stay sharp. Scroll the picture inside each
// frame independently, leaving the playback controls and captions in reach.
function fitFrames() {
  for (const frame of frames) {
    // In guided mode the real stage is inside the shared SVG. The frame
    // keeps its normal scrolling dimensions for independent touch panning.
    const surface = frame.firstElementChild;
    const svg = surface.dataset.stage ? $(surface.dataset.stage) : surface;
    // A guided plot may already have a temporary close-up. Size the
    // scrollable surface from the full camera, which returns on zoom.
    const box = frame.id === 'solo' ? svg.viewBox.baseVal : { width: 760, height: 900 };
    const w = frame.clientWidth, h = frame.clientHeight;
    if (!enlarged || !w || !h) {
      surface.style.removeProperty('width');
      surface.style.removeProperty('height');
      continue;
    }
    const scale = Math.min(w / box.width, h / box.height);
    const detail = Math.max(scale * 1.75, Math.min(.92, scale * 2.2));
    surface.style.width = Math.max(w, Math.round(box.width * detail)) + 'px';
    surface.style.height = Math.max(h, Math.round(box.height * detail)) + 'px';
    frame.scrollLeft = (frame.scrollWidth - w) / 2;
    frame.scrollTop = (frame.scrollHeight - h) / 2;
  }
}

export function setZoom(on) {
  enlarged = on;
  body.classList.toggle('zoomed', on);
  zoom.setAttribute('aria-pressed', String(on));
  zoom.querySelector('span').textContent = on ? 'Fit' : 'Zoom';
  zoom.title = on ? 'Fit the whole diagram' : 'Enlarge the diagrams, then drag to explore';
  $('tip').hidden = true;
  fitFrames();
}

export function initLayout(redraw, centerLinks) {
  function refresh() {
    redraw();
    if (enlarged) centerLinks();
  }
  arrange();
  methods.addEventListener('click', () => {
    if (drawerOpen()) closeDrawer();
    else {
      setGallery(gallery.hidden);
      if (drawerOpen()) $('compareBtn').focus({ preventScroll: true });
    }
    redraw();
  });
  $('shade').addEventListener('click', closeDrawer);
  zoom.addEventListener('click', () => {
    setZoom(!enlarged);
    refresh();
  });
  compact.addEventListener('change', () => {
    arrange();
    setZoom(false);
    redraw();
  });
  window.addEventListener('resize', () => {
    $('tip').hidden = true;
    redraw();
    if (enlarged) { fitFrames(); refresh(); }
  });
  // A tap outside a vector dismisses its hover card on a touch screen.
  document.addEventListener('pointerdown', e => {
    if (e.pointerType === 'touch') $('tip').hidden = true;
  }, true);
}
