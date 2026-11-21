// node build.js results.json out.docx
const fs = require('fs');
const L = require('./lib');
const { D } = L;
const R = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
R.fig = n => (R.figdir || '/home/claude/rx/figs/') + n;
const front = require('./s1_front')(R);
const meth = require('./s2_methods')(R);
const res = fs.existsSync(__dirname + '/s3_results.js') ? require('./s3_results')(R) : [];
const end = fs.existsSync(__dirname + '/s4_end.js') ? require('./s4_end')(R) : [];
// assemble sections: normal blocks -> 2 columns; {wide:[...]} -> 1 column; {algo} -> column block
const sections = [L.section(front.title, 1, true)];
let cur = [];
const flush = () => { if (cur.length) { sections.push(L.section(cur, 2)); cur = []; } };
for (const blk of [...front.intro, ...meth, ...res, ...end]) {
  if (blk && blk.wide) { flush(); sections.push(L.section(blk.wide, 1)); }
  else if (blk && blk.algo) { cur.push(blk.algo); cur.push(new L.Paragraph({ children: [], spacing: { after: 80 } })); }
  else if (blk && blk.refs) { cur.push(...L.refList()); }
  else cur.push(blk);
}
flush();
const doc = new D.Document({ styles: { default: { document: { run: { font: L.FONT, size: 20 } } } }, sections });
D.Packer.toBuffer(doc).then(b => { fs.writeFileSync(process.argv[3], b); console.log('ok', process.argv[3], 'refs cited:', L.citeOrder.length, 'of', Object.keys(L.REFS).length);
  const unused = Object.keys(L.REFS).filter(k => !L.citeOrder.includes(k)); if (unused.length) console.log('UNCITED:', unused.join(', ')); });
