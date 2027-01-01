// Run without a DOM. Endpoints are measured in the shared canvas's pixels.
import assert from 'node:assert/strict';
import { guideTimeline } from '../js/guides/index.js';
import { chapter, link, view } from '../js/guides/parts.js';
import { routes } from '../js/link-path.js';

const a = { spec: { id: 'a' }, keys: [1, 2, 3, 4] };
const b = { spec: { id: 'b' }, key: 5 };
const example = {
  ids: ['a', 'b'],
  script: () => [chapter('Keys', 'Compare the keys', view('score', 'Four'), view('score', 'One'),
    link(['4 keys', '1 key'], s => s.keys, s => s.key, 'different'))],
};
for (const sides of [[a, b], [b, a]]) {
  const [seg] = guideTimeline(example, sides, 0).segs;
  assert.equal(seg.connection.label, sides[0] === a ? '4 keys vs. 1 key' : '1 key vs. 4 keys');
  const pins = seg.connection.pick.map((pick, i) => pick(sides[i], 1));
  assert.deepEqual(pins, sides.map(s => s.keys || s.key));
}

// Both panel orders and orientations, including a short, wide phone.
for (const vertical of [true, false]) {
  for (const sign of [1, -1]) {
    const slot = { x: 0, y: 0, width: 300, height: 192 };
    const center = vertical ? [159, sign > 0 ? 207 : -15] : [sign > 0 ? 340 : -40, 91];
    const connect = (boxes, blocks = []) => routes(boxes, slot, blocks, vertical, sign, ...center);
    const cell = { x: 122, y: 76, w: 6, h: 6 };
    const heads = Array.from({ length: 4 }, (_, i) => ({ ...cell, y: cell.y + 11 * i }));
    // In portrait the four query pins should fan away from the adjacent keys.
    if (vertical) assert.ok(connect(heads).every(pin => pin.x < cell.x));
    const caches = Array.from({ length: 3 }, (_, i) => ({ ...cell, x: 40 + 90 * i, w: 68, h: 100 }));
    for (const boxes of [[cell], heads, caches]) {
      const paths = connect(boxes);
      assert.equal(paths.length, boxes.length);
      assert.equal(new Set(paths.map(p => p.x + ',' + p.y)).size, boxes.length);
      for (const { x, y, d } of paths) {
        assert.ok(d.startsWith(`M${x} ${y} `));
        assert.ok(d.endsWith(center.join(' ')));
        assert.doesNotMatch(d, /NaN|undefined|Infinity/);
      }
    }
    const barrier = { lo: sign > 0 ? 140 : 25, hi: sign > 0 ? 160 : 45,
      top: 65, bottom: 136, cost: 320 };
    assert.notEqual(connect([cell], [barrier])[0].d, connect([cell])[0].d);
  }
}
console.log('Comparison links checked in both orientations and panel orders.');
