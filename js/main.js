import { initLayout, fitIntro, fitOverview, tightenPlots, soloWidth, closeDrawer, drawerOpen, setZoom } from './layout.js';
import { DsaScene } from './dsa-scene.js';
import { LoopScene } from './loop-scene.js';
import { CompressedScene } from './compressed-scene.js';
import { EngramScene } from './engram-scene.js';
import { Scene } from './scene.js';
import { StateScene } from './state-scene.js';
import { NeuronScene } from './neuron-scene.js';
import { SlotScene } from './slot-scene.js';
import { CellScene } from './cell-scene.js';
import { TapeScene } from './tape-scene.js';
import { Clock, locate, buildTimeline, BEAT_ORDER, firstAndLastTimeline, remapPlaybackTime, skipFrame } from './timeline.js';
import { MemoryChart } from './chart.js';
import { guideFor, guideTimeline, partners } from './guides/index.js';
import { guideCanvas } from './guide-canvas.js';
import { makePlayer, chapterStop, resultTime } from './guide-player.js';
import { tokenize, makeWeights, compute, VARIANTS, GROUPS, variant, fullName } from './model.js';

const $ = (id) => document.getElementById(id);
const DEFAULT = 'the cat sat on the mat';

const localFile = location.protocol === 'file:';
const params = new URLSearchParams(localFile && location.hash ? location.hash.slice(1) : location.search);
let spec = variant(params.get('v') || 'single');
let words = null;
let playbackMode = params.get('playback') === 'ends' ? 'ends' : 'all';
let fullTimeline = null;
// Each method opens on its overview (a static frame); playing, stepping or scrubbing
// switches to the walkthrough.
let overview = true;
// 'single': one method on the full stage. 'compare': two methods side by side.
let mode = 'single';
let pair = [];
let picking = null; // ids picked so far while choosing two methods to compare
let guide = null;
let lesson = null; // saved ordinary playback cursor, and the token under study

const tip = $('tip');
const caption = $('caption');
const caps = [$('capA'), $('capB')];

const hooks = () => ({
  onHover: showTip,
  canInspect: kind => (kind !== 'o' || !lesson || overview) && !clock.playing && locate(clock.tl, clock.time).seg?.id !== 'skip',
  onPick: (i) => {
    if (lesson) return startLesson(i);
    let seg = clock.tl.segs.find((s) => s.t === i && s.id === 'focus');
    // Explicitly inspecting a middle token restores the complete walkthrough.
    if (!seg && playbackMode === 'ends') {
      changePlayback('all');
      seg = clock.tl.segs.find(s => s.t === i && s.id === 'focus');
    }
    if (seg) walk(() => clock.seek(seg.start));
  },
  redraw: () => clock.seek(clock.time),
});
// One scene per stage; it is replaced when a method from the other family is loaded.
const STAGES = { single: [$('stage'), { get width() { return soloWidth(); } }], a: [$('stageA'), { width: 760 }], b: [$('stageB'), { width: 760 }] };
const SCENES = {
  dsa: DsaScene, compressed: CompressedScene, loop: LoopScene, engram: EngramScene,
  state: StateScene, neurons: NeuronScene, slots: SlotScene, cell: CellScene, tape: TapeScene,
};
function sceneFor(old, stage, v) {
  const Cls = SCENES[v.family] ?? Scene;
  const [svg, opts] = STAGES[stage];
  if (old?.constructor === Cls && old.W === opts.width) return old;
  old?.world.remove();
  svg.setAttribute('viewBox', `0 0 ${opts.width} 900`);
  return new Cls(svg, { ...hooks(), ...opts });
}
let scene = sceneFor(null, 'single', spec);
// compare panels frame a narrower world
const sides = [sceneFor(null, 'a', VARIANTS[0]), sceneFor(null, 'b', VARIANTS[0])];
const panels = ['A', 'B'].map(id => ({
  svg: $('stage' + id), name: $('method' + id), label: $('label' + id),
}));
const canvas = guideCanvas($('guideCanvas'), panels, () => draw(clock.time));
const renderLesson = makePlayer(panels, $('chapterTitle'), $('chapterCaption'), $('chapterIndex'), canvas);

const clock = new Clock(draw, updateUI);
// memory against tokens read; shown in the hover card of a cache or state box
const memorySvg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
memorySvg.setAttribute('class', 'tip-chart');
const memory = new MemoryChart(memorySvg);

function setCaption(node, { caption: text, captionOpacity }) {
  if (node.textContent !== text) node.textContent = text;
  node.style.opacity = captionOpacity;
}

function draw(time) {
  if (lesson && $('lesson').hidden !== overview) syncGuide();
  if (lesson && !overview) renderLesson(sides, clock.tl, time, tightenPlots());
  else if (mode === 'compare') drawCompare(time);
  else {
    scene.world.style.opacity = 1;
    if (overview) setCaption(caption, scene.drawOverview());
    else {
      const { seg, p } = locate(clock.tl, time);
      setCaption(caption, drawPlaybackBeat(scene, seg, p));
    }
    fitOverview(scene, overview);
  }
  memory.progress((mode === 'compare' ? sides : [scene]).map((sc) => sc.memN));
}

// In compare, one side can have fewer steps (a CTM thinks for a fixed number of ticks):
// past its last step it holds its final frame.
function drawBeatClamped(sc, id, t, p) {
  if (id === 'intro' || (id === 'focus' && t === 0)) fitIntro(sc);
  if (t > sc.T - 1) return sc.drawBeat('outro', sc.T - 1, 1);
  return sc.drawBeat(id, t, p);
}

function drawPlaybackBeat(sc, seg, p) {
  sc.world.style.opacity = 1;
  if (seg.id !== 'skip') return drawBeatClamped(sc, seg.id, seg.t, p);
  const frame = skipFrame(seg, p);
  drawBeatClamped(sc, frame.id, frame.t, frame.p);
  sc.world.style.opacity = frame.opacity;
  return frame;
}

function setPlaybackTimeline(tl) {
  fullTimeline = tl;
  clock.setTimeline(playbackMode === 'ends' ? firstAndLastTimeline(tl) : tl, 0);
}

function changePlayback(value) {
  const wasPlaying = clock.playing;
  clock.pause();
  playbackMode = value;
  const next = playbackMode === 'ends' ? firstAndLastTimeline(fullTimeline) : fullTimeline;
  const time = remapPlaybackTime(clock.tl, next, clock.time);
  tip.hidden = true;
  clock.setTimeline(next, time);
  buildTicks();
  updateURL();
  if (wasPlaying) clock.play();
}

// Both sides play the same beat at the same moment. A beat lasts as long as the slower
// side needs; the faster side finishes and holds. A beat only one side has (MLA's
// rebuild) leaves the other side holding its previous frame.
function drawCompare(time) {
  if (overview) {
    // same token and same zoom on both sides (the taller layout sets the zoom)
    // Sparse retrieval needs a full enough history for selection, whichever side it is on.
    const sparse = sides.find(sc => sc.spec.group === 'sparse');
    const t = sparse ? sparse.T - 1 : sides[0].posterToken([sides[1]]);
    const s = Math.min(...sides.map((sc) => sc.camPoster().s));
    sides.forEach((sc, j) => {
      sc.world.style.opacity = 1;
      setCaption(caps[j], sc.drawOverview(Math.min(t, sc.T - 1), sc.camPosterAt(s)));
    });
    return;
  }
  const { seg, p } = locate(clock.tl, time);
  const local = p * seg.dur;
  sides.forEach((sc, j) => {
    const own = seg.own?.[j];
    const progress = seg.id === 'skip' ? p : own ? Math.min(1, local / own) : 1;
    setCaption(caps[j], drawPlaybackBeat(sc, seg, progress));
  });
}

function mergedTimeline(a, b) {
  const durs = [a, b].map((tl) => new Map(tl.segs.map((s) => [`${s.id}:${s.t}`, s.dur])));
  const T = Math.max(sides[0].T, sides[1].T);
  const list = [];
  const push = (id, t) => {
    const own = durs.map((m) => m.get(`${id}:${t}`) || 0);
    if (own[0] || own[1]) list.push({ id, t, own, dur: Math.max(...own) });
  };
  push('intro', 0);
  for (let t = 0; t < T; t++) BEAT_ORDER.forEach((id) => push(id, t));
  push('outro', T - 1);
  return buildTimeline(list);
}

// leave the overview, then act on the walkthrough
function walk(action) {
  if (overview) {
    overview = false;
    if (clock.time >= clock.tl.total - 1) clock.time = 0;
  }
  action();
}

function showOverview() {
  clock.pause();
  overview = true;
  clock.seek(0);
}

// ---------- methods ----------

const stepsFor = (v) => compute(words, v, makeWeights(v));

// Open one method on the full stage, on its overview.
function selectMethod(id) {
  closeDrawer();
  setZoom(false);
  guide = lesson = null;
  mode = 'single';
  $('solo').hidden = false;
  spec = variant(id);
  clock.pause();
  overview = true;
  memory.set([spec], words.length);
  scene = sceneFor(scene, 'single', spec);
  setPlaybackTimeline(scene.load(stepsFor(spec), spec));
  afterLoad();
}

function enterCompare(a, b) {
  closeDrawer();
  setZoom(false);
  lesson = null;
  guide = guideFor(a, b);
  mode = 'compare';
  pair = [variant(a), variant(b)];
  clock.pause();
  overview = true;
  memory.set(pair, words.length);
  sides[0] = sceneFor(sides[0], 'a', pair[0]);
  sides[1] = sceneFor(sides[1], 'b', pair[1]);
  const tls = sides.map((sc, j) => sc.load(stepsFor(pair[j]), pair[j]));
  setPlaybackTimeline(mergedTimeline(...tls));
  afterLoad();
}

// A lesson follows a single token through both methods. No model is recomputed
// when changing presentation, and the ordinary walkthrough keeps its cursor.
function startLesson(token, play = false) {
  if (!guide) return;
  clock.pause();
  const previous = lesson && !overview ? locate(clock.tl, clock.time) : null;
  lesson ??= { tl: clock.tl, time: clock.time, overview };
  lesson.token = token ?? guide.defaultToken?.(words) ?? words.length - 1;
  overview = false;
  const select = $('focusToken');
  select.replaceChildren();
  words.forEach((word, i) => {
    const option = document.createElement('option');
    option.textContent = (i + 1) + '. ' + word;
    option.value = i;
    select.appendChild(option);
  });
  select.value = lesson.token;
  const tl = guideTimeline(guide, sides, lesson.token);
  // Changing tokens keeps the same question when it still applies. A short
  // prefix can legitimately omit chapters about ranking completed summaries.
  const match = previous && tl.segs.find(s => s.title === previous.seg.title);
  const time = play ? (match ? match.start + previous.p * match.dur : 0) : resultTime(match || tl.segs[0]);
  syncGuide();
  clock.setTimeline(tl, time);
  afterLoad();
  if (play) clock.play();
}

function stopLesson() {
  const saved = lesson;
  clock.pause();
  lesson = null;
  overview = saved.overview;
  clock.setTimeline(saved.tl, saved.time);
  afterLoad();
}

function syncGuide() {
  const active = !!lesson && !overview;
  $('compare').classList.toggle('guided', active);
  canvas.mount(active);
  if (!active) {
    for (const id of ['stageA', 'stageB']) $(id).setAttribute('viewBox', '0 0 760 900');
  }
  $('lesson').hidden = !active;
  $('playback').hidden = !!lesson;
  $('focusToken').hidden = !lesson;
  $('guideOption').hidden = mode !== 'compare';
  for (const [id, direction, arrow] of [['back', 'Previous', '←'], ['fwd', 'Next', '→']]) {
    const action = direction + (lesson ? ' chapter' : ' beat');
    $(id).setAttribute('aria-label', action);
    $(id).title = action + ' (' + arrow + ')';
  }
  $('quickGuide').hidden = mode !== 'compare';
  for (const id of ['guided', 'quickGuide']) {
    $(id).disabled = !guide;
    $(id).setAttribute('aria-checked', String(!!lesson));
    $(id).setAttribute('aria-description', guide?.question ?? 'No guided comparison for this pair.');
  }
}

function toggleGuide() {
  closeDrawer();
  setZoom(false);
  if (lesson) stopLesson();
  else startLesson(undefined, true);
}
$('guided').addEventListener('click', toggleGuide);
$('quickGuide').addEventListener('click', toggleGuide);
$('focusToken').addEventListener('change', e => startLesson(Number(e.target.value), clock.playing));

function reframe() {
  if (mode === 'compare') updatePanelLabels();
  if (mode === 'single' && scene.W !== soloWidth()) {
    const steps = scene.steps;
    scene = sceneFor(scene, 'single', spec);
    scene.load(steps, spec);
  }
  draw(clock.time);
}

function afterLoad() {
  const comparing = mode === 'compare';
  $('compare').hidden = !comparing;
  $('solo').hidden = comparing;
  caption.style.display = comparing ? 'none' : '';
  syncGuide();
  tip.hidden = true;
  buildTicks();
  renderNav();
  document.title = `${comparing ? pair.map((v) => v.abbr || v.name).join(' vs ') : fullName(spec)}: attention mental models`;
  updateURL();
}

function updateURL() {
  const q = new URLSearchParams();
  if (mode === 'compare') q.set('compare', pair.map(v => v.id).join(','));
  else if (spec.id !== 'single') q.set('v', spec.id);
  if (playbackMode === 'ends') q.set('playback', 'ends');
  if (lesson) {
    q.set('guide', '1');
    q.set('token', lesson.token + 1);
  }
  // A standalone export can change its fragment even with a file: origin.
  try {
    if (localFile) history.replaceState(null, '', '#' + (q.size ? q : 'v=single'));
    else if (location.protocol === 'http:' || location.protocol === 'https:') {
      history.replaceState(null, '', location.pathname + (q.size ? `?${q}` : ''));
    }
  } catch (error) {
    // Some embedded viewers allow scripts but disallow history changes.
    if (error.name !== 'SecurityError') throw error;
  }
}

function load(text) {
  const r = tokenize(text);
  $('sentence').classList.toggle('bad', !!r.error);
  if (r.error) return;
  words = r.words;
  if (mode === 'compare') {
    const guided = !!lesson;
    enterCompare(pair[0].id, pair[1].id);
    if (guided) startLesson();
  }
  else selectMethod(spec.id);
}

// ---------- navigator ----------

function startPicking() {
  picking = [];
  renderNav();
}

function cancelPicking() {
  picking = null;
  renderNav();
}

function onItem(id) {
  if (picking) {
    picking = picking.includes(id) ? picking.filter((x) => x !== id) : [...picking, id];
    if (picking.length === 2) {
      const [a, b] = picking;
      picking = null;
      enterCompare(a, b);
    } else renderNav();
    return;
  }
  closeDrawer();
  if (mode === 'single' && id === spec.id) showOverview();
  else selectMethod(id);
}

function buildNav() {
  const nav = $('nav');
  const head = document.createElement('div');
  head.className = 'nav-head';
  const hint = document.createElement('span');
  hint.id = 'navHint';
  hint.className = 'nav-hint';
  const btn = document.createElement('button');
  btn.id = 'compareBtn';
  btn.className = 'nav-compare';
  btn.addEventListener('click', () => {
    if (picking) cancelPicking();
    else if (mode === 'compare') selectMethod(pair[0].id);
    else startPicking();
  });
  head.append(hint, btn);
  const matches = document.createElement('div');
  matches.className = 'matches-list';
  matches.id = 'matches';
  // Only the pick/cancel controls stay pinned. The list of guides can
  // be taller than the drawer on a landscape phone.
  nav.append(head, matches);

  GROUPS.forEach((g) => {
    for (const v of VARIANTS.filter((x) => x.group === g.id)) {
      const item = document.createElement('div');
      item.className = 'nav-item';
      item.dataset.id = v.id;
      const name = document.createElement('button');
      name.className = 'nav-name';
      name.textContent = v.name;
      if (v.abbr) {
        const ab = document.createElement('span');
        ab.className = 'nav-abbr';
        ab.textContent = v.abbr;
        name.appendChild(ab);
      }
      const mark = document.createElement('span');
      mark.className = 'nav-mark';
      name.appendChild(mark);
      item.appendChild(name);
      // the whole card selects (its hover background says so); paper links just open the paper
      item.addEventListener('click', (e) => {
        if (!e.target.closest('a')) onItem(v.id);
      });
      const papers = document.createElement('div');
      papers.className = 'nav-papers';
      for (const p of v.papers) {
        const a = document.createElement('a');
        a.href = p.url;
        a.target = '_blank';
        a.rel = 'noopener';
        a.textContent = p.label;
        papers.appendChild(a);
      }
      item.appendChild(papers);
      nav.appendChild(item);
    }
  });
}

function updatePanelLabels() {
  const stacked = getComputedStyle($('compare')).flexDirection === 'column';
  const labels = stacked ? ['top', 'bottom'] : ['left', 'right'];
  for (const [i, id] of ['A', 'B'].entries()) {
    $('stage' + id).setAttribute('aria-label', labels[i] + ' method');
    const mark = $('nav').querySelector(`[data-id="${pair[i].id}"] .nav-mark`);
    mark.textContent = labels[i];
  }
}

function renderNav() {
  const nav = $('nav');
  const first = picking?.[0];
  const related = first ? partners(first) : [];
  const matches = $('matches');
  matches.hidden = !first;
  matches.replaceChildren();
  matches.classList.toggle('many', related.length > 3);
  if (first) {
    const method = variant(first);
    const heading = document.createElement('div');
    heading.textContent = (related.length ? 'Guides with ' : 'No guides with ') + (method.abbr || method.name);
    matches.appendChild(heading);
    nav.scrollTop = 0;
    for (const id of related) {
      const button = document.createElement('button');
      const v = variant(id);
      button.textContent = v.abbr || v.name;
      button.title = guideFor(first, id).question;
      button.addEventListener('click', () => onItem(id));
      matches.appendChild(button);
    }
  }
  nav.classList.toggle('picking', !!picking);
  $('navHint').textContent = picking ? (picking.length ? 'pick one more' : 'pick two methods') : '';
  $('compareBtn').textContent = picking ? 'cancel' : mode === 'compare' ? 'close compare' : 'compare';
  const sideOf = (id) => pair.findIndex((v) => v.id === id);
  for (const item of nav.querySelectorAll('.nav-item')) {
    const id = item.dataset.id;
    const picked = picking?.includes(id);
    const side = mode === 'compare' && !picking ? sideOf(id) : -1;
    const on = picking ? picked : mode === 'compare' ? side >= 0 : id === spec.id;
    item.classList.toggle('on', !!on);
    const partner = related.includes(id);
    item.classList.toggle('partner', partner);
    item.querySelector('.nav-mark').textContent = picked ? String(picking.indexOf(id) + 1) : partner ? 'guided' : '';
    if (on && !picking && !$('gallery').hidden) item.scrollIntoView({ block: 'nearest' });
  }
  if (mode === 'compare') updatePanelLabels();
}

// ---------- transport ----------

function updateUI() {
  const total = clock.tl.total || 1;
  const pct = overview ? 0 : (clock.time / total) * 100;
  $('fill').style.width = `${pct}%`;
  $('scrub').setAttribute('aria-valuenow', Math.round(pct));
  $('head').style.left = `${pct}%`;
  $('playIcon').setAttribute('d', clock.playing ? 'M7 5h3.5v14H7zM13.5 5H17v14h-3.5z' : 'M8 5l11 7-11 7z');
  $('overview').classList.toggle('on', overview);
  $('playback').value = playbackMode;
}

function buildTicks() {
  const ticks = $('ticks');
  ticks.replaceChildren();
  ticks.classList.toggle('chapters', !!lesson);
  const total = clock.tl.total;
  const steps = (mode === 'compare' ? (sides[0].T >= sides[1].T ? sides[0] : sides[1]) : scene).steps;
  for (const s of clock.tl.segs) {
    if (!lesson && s.id !== 'focus' && s.id !== 'skip') continue;
    const d = document.createElement('div');
    d.className = 'tick';
    if (lesson) d.title = s.title;
    d.style.left = `${((s.id === 'skip' ? s.start + s.dur / 2 : s.start) / total) * 100}%`;
    const label = document.createElement('span');
    label.textContent = lesson ? ticks.children.length + 1 : s.id === 'skip' ? `… ${s.skipped} token${s.skipped === 1 ? '' : 's'}` : steps[s.t].word;
    if (s.id === 'skip') d.classList.add('skip-tick');
    d.appendChild(label);
    ticks.appendChild(d);
  }
}

function step(direction) {
  if (!lesson) return direction > 0 ? clock.forward() : clock.back();
  const target = chapterStop(clock.tl, clock.time, direction);
  clock.pause();
  if (direction > 0) clock.play(target);
  else clock.seek(target);
}

const scrub = $('scrub');
let dragging = false;
const seekFromEvent = (e) => {
  const r = scrub.getBoundingClientRect();
  clock.seek(((e.clientX - r.left) / r.width) * clock.tl.total);
};
scrub.addEventListener('pointerdown', (e) => {
  dragging = true;
  scrub.setPointerCapture(e.pointerId);
  clock.pause();
  overview = false;
  seekFromEvent(e);
});
scrub.addEventListener('pointermove', (e) => dragging && seekFromEvent(e));
scrub.addEventListener('pointerup', () => (dragging = false));

$('play').addEventListener('click', () => walk(() => clock.toggle()));
$('fwd').addEventListener('click', () => walk(() => step(1)));
$('back').addEventListener('click', () => walk(() => step(-1)));
$('overview').addEventListener('click', showOverview);
$('playback').addEventListener('change', e => changePlayback(e.target.value));

const SPEEDS = [0.5, 1, 1.5, 2];
$('speed').addEventListener('click', (e) => {
  clock.speed = SPEEDS[(SPEEDS.indexOf(clock.speed) + 1) % SPEEDS.length];
  e.currentTarget.textContent = `${clock.speed}×`;
});

$('sentence').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    load(e.target.value);
    e.target.blur();
  }
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && drawerOpen()) {
    if (picking) cancelPicking();
    else closeDrawer();
    return;
  }
  if (e.target.matches?.('input, select')) return;
  if (e.key === ' ' && e.target.matches?.('#guided, #quickGuide, #methods, #zoom, .nav button')) return;
  if (e.key === ' ') {
    e.preventDefault();
    walk(() => clock.toggle());
  } else if (e.key === 'ArrowRight') {
    e.preventDefault();
    walk(() => step(1));
  } else if (e.key === 'ArrowLeft') {
    e.preventDefault();
    walk(() => step(-1));
  } else if (e.key === 'o') {
    showOverview();
  } else if (e.key === 'Escape') {
    if (picking) cancelPicking();
    else if (mode === 'compare') selectMethod(pair[0].id);
  } else if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && mode === 'single' && !picking) {
    e.preventDefault();
    const i = VARIANTS.indexOf(spec) + (e.key === 'ArrowDown' ? 1 : -1);
    if (VARIANTS[i]) selectMethod(VARIANTS[i].id);
  }
});

// ---------- tooltip ----------

function showTip(info) {
  if (!info) {
    tip.hidden = true;
    return;
  }
  // Scene-built strings: words are escaped there; markup is limited to <sub>/<sup>.
  tip.innerHTML = `<div class="t">${info.title}</div>${info.html ? `<div class="s">${info.html}</div>` : ''}`;
  if (info.chart) tip.appendChild(memorySvg);
  tip.hidden = false;
  const pad = 14;
  const w = tip.offsetWidth;
  const h = tip.offsetHeight;
  let x = info.clientX + pad;
  let y = info.clientY + pad;
  if (x + w > innerWidth - 8) x = info.clientX - w - pad;
  if (y + h > innerHeight - 8) y = info.clientY - h - pad;
  tip.style.left = `${Math.max(8, x)}px`;
  tip.style.top = `${Math.max(8, y)}px`;
}

// ---------- start ----------

$('sentence').value = DEFAULT;
words = tokenize(DEFAULT).words;
buildNav();
initLayout(reframe, canvas.centerLinks);
const cmp = (params.get('compare') || '').split(',').filter((id) => VARIANTS.some((v) => v.id === id));
if (cmp.length === 2 && cmp[0] !== cmp[1]) {
  enterCompare(cmp[0], cmp[1]);
  const token = Number(params.get('token')) - 1;
  if (params.get('guide') === '1') startLesson(Number.isInteger(token) && token >= 0 && token < words.length ? token : undefined);
}
else selectMethod(spec.id);

// Handle for inspection and frame-by-frame export: attn.clock.seek(ms) draws that exact frame
// (call attn.walk() first to leave the overview).
window.attn = {
  clock,
  get scene() {
    return scene;
  },
  sides,
  walk: () => (overview = false),
  overview: showOverview,
  compare: enterCompare,
};
