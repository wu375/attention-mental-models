import { buildTimeline } from '../timeline.js';
import { mlaDsa } from './mla-dsa.js';
import { mambaGdn } from './mamba2-gdn.js';
import { csaHca } from './csa-hca.js';
import { singleLoop } from './single-loop.js';
import { gdnTitans } from './gdn-titans.js';
import { mhaMqa } from './mha-mqa.js';
import { mqaMla } from './mqa-mla.js';
import { lstmNtm } from './lstm-ntm.js';
import { cmmPctm } from './cmm-pctm.js';
import { engramTitans } from './engram-titans.js';
import { repeatedSuffix } from './engram.js';
import { singleMha } from './single-mha.js';
import { singleLinear } from './single-linear.js';
import { singleMamba } from './single-mamba2.js';
import { singleGdn } from './single-gdn.js';
import { singleDsa } from './single-dsa.js';
import { singleCsa } from './single-csa.js';
import { singleHca } from './single-hca.js';
import { singleEngram } from './single-engram.js';
import { mhaMla } from './mha-mla.js';
import { dsaCsa } from './dsa-csa.js';

// Keep one canonical script per pair. Reversing the panels also swaps the endpoint selectors.
export const guides = [
  { ids: ['mla', 'dsa'], question: 'Which tokens get a full attention score?', script: mlaDsa },
  { ids: ['mamba2', 'gdn'], question: 'What if the state can already predict part of the value?', script: mambaGdn, defaultToken: repeatedToken },
  { ids: ['csa', 'hca'], question: 'How much history should each query read?', script: csaHca },
  { ids: ['single', 'loop'], question: 'What changes when the same block runs again?', script: singleLoop },
  { ids: ['gdn', 'titans'], question: 'How does a prediction error change memory?', script: gdnTitans },
  { ids: ['mha', 'mqa'], question: 'Do all four queries need their own keys and values?', script: mhaMqa },
  { ids: ['mqa', 'mla'], question: 'What can four cached numbers represent?', script: mqaMla },
  { ids: ['lstm', 'ntm'], question: 'How do you forget and write at a chosen location?', script: lstmNtm },
  { ids: ['cmm', 'pctm'], question: 'Where does experience go between ticks?', script: cmmPctm },
  { ids: ['engram', 'titans'], question: 'Does reading a phrase change the memory itself?', script: engramTitans, defaultToken: repeatedSuffix },
  { ids: ['single', 'mha'], question: 'How do four heads read the same token differently?', script: singleMha },
  { ids: ['single', 'linear'], question: 'Can a running sum replace the cache?', script: singleLinear },
  { ids: ['single', 'mamba2'], question: 'What happens to an earlier token as the state decays?', script: singleMamba },
  { ids: ['single', 'gdn'], question: 'What changes if memory predicts the value before writing?', script: singleGdn, defaultToken: repeatedToken },
  { ids: ['single', 'dsa'], question: 'Which positions earn a full attention score?', script: singleDsa },
  { ids: ['single', 'csa'], question: 'Which summary carries a token into the read?', script: singleCsa },
  { ids: ['single', 'hca'], question: 'What survives when several tokens share a summary?', script: singleHca },
  { ids: ['single', 'engram'], question: 'How does a phrase look up a memory?', script: singleEngram, defaultToken: repeatedSuffix },
  { ids: ['mha', 'mla'], question: 'How can a latent replace four cached pairs?', script: mhaMla },
  { ids: ['dsa', 'csa'], question: 'What gets ranked, positions or summaries?', script: dsaCsa },
];

export function guideFor(a, b) {
  return guides.find(g => a !== b && g.ids.includes(a) && g.ids.includes(b));
}

export function partners(id) {
  return guides.filter(g => g.ids.includes(id)).map(g => g.ids.find(x => x !== id));
}

export function guideTimeline(guide, sides, token) {
  const reversed = sides[0].spec.id !== guide.ids[0];
  const [a, b] = reversed ? [sides[1], sides[0]] : sides;
  const chapters = guide.script(a, b, token);
  const ordered = values => reversed ? [values[1], values[0]] : values;
  return buildTimeline(chapters.map(({ views, connection, ...chapter }, i) => ({
    ...chapter,
    connection: {
      kind: connection.kind,
      pick: ordered(connection.pick),
      label: Array.isArray(connection.label) ? ordered(connection.label).join(' vs. ') : connection.label,
    },
    id: 'chapter' + i, t: token, views: ordered(views),
  })));
}

function repeatedToken(words) {
  const index = words.findIndex((word, i) => words.indexOf(word) < i);
  return index < 0 ? words.length - 1 : index;
}
