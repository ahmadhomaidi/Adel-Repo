// Minimal JOIV-style document builder on top of docx-js (Times New Roman, A4, 2-column body,
// single-column sections for wide figures/tables). Inline markup:
//   **bold**  *italic*  _{sub}  ^{sup}  [@key1,key2] (IEEE citation, numbered by first appearance)
const fs = require('fs');
const D = require('docx');
const { Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, BorderStyle, AlignmentType,
  SectionType, Footer, PageNumber, ShadingType, VerticalAlign } = D;
const FONT = 'Times New Roman';
const REFS = JSON.parse(fs.readFileSync(__dirname + '/refs.json', 'utf8'));
const citeOrder = [];
function citeNum(k) {
  if (!REFS[k]) throw new Error('unknown ref ' + k);
  let i = citeOrder.indexOf(k); if (i < 0) { citeOrder.push(k); i = citeOrder.length - 1; } return i + 1;
}
function fmtCites(keys) {
  const n = keys.map(citeNum).sort((a, b) => a - b); const out = []; let i = 0;
  while (i < n.length) { let j = i; while (j + 1 < n.length && n[j + 1] === n[j] + 1) j++;
    if (j - i >= 2) out.push(`[${n[i]}]–[${n[j]}]`); else for (let t = i; t <= j; t++) out.push(`[${n[t]}]`); i = j + 1; }
  return out.join(', ');
}
// tokenizer for inline markup
function runs(text, base = {}) {
  const size = base.size || 20; const out = [];
  text = text.replace(/\[@([^\]]+)\]/g, (_, ks) => fmtCites(ks.split(',').map(s => s.trim())));
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]*\}|\^\{[^}]*\})/g; let last = 0, m;
  const push = (t, o = {}) => { if (t) out.push(new TextRun({ text: t, font: FONT, size, bold: base.bold, italics: base.italics, color: base.color, ...o })); };
  while ((m = re.exec(text))) {
    push(text.slice(last, m.index)); const s = m[0];
    if (s.startsWith('**')) push(s.slice(2, -2), { bold: true });
    else if (s.startsWith('*')) push(s.slice(1, -1), { italics: true });
    else if (s.startsWith('_{')) push(s.slice(2, -1), { subScript: true });
    else push(s.slice(2, -1), { superScript: true });
    last = m.index + s.length;
  }
  push(text.slice(last)); return out;
}
const body = (t, o = {}) => new Paragraph({ children: runs(t, o), alignment: AlignmentType.JUSTIFIED, indent: o.noIndent ? undefined : { firstLine: 202 }, spacing: { after: 0, line: 240 } });
const h1 = t => new Paragraph({ children: [new TextRun({ text: t, font: FONT, size: 20, smallCaps: true })], alignment: AlignmentType.CENTER, spacing: { before: 200, after: 100 }, keepNext: true });
const h2 = t => new Paragraph({ children: [new TextRun({ text: t, font: FONT, size: 20, italics: true })], spacing: { before: 120, after: 60 }, keepNext: true });
const h3 = (t, rest) => new Paragraph({ children: [new TextRun({ text: t + ' ', font: FONT, size: 20, italics: true }), ...runs(rest)], alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 202 }, spacing: { after: 0, line: 240 } });
const item = (lbl, t) => new Paragraph({ children: runs(lbl + '\t' + t), alignment: AlignmentType.JUSTIFIED, indent: { left: 300, hanging: 300 }, spacing: { after: 20 } });
const caption = t => new Paragraph({ children: runs(t, { size: 16 }), alignment: AlignmentType.CENTER, spacing: { after: 140, before: 40 } });
const tabTitle = (num, t) => [
  new Paragraph({ children: [new TextRun({ text: 'TABEL ' + num, font: FONT, size: 16 })], alignment: AlignmentType.CENTER, spacing: { before: 160, after: 0 }, keepNext: true }),
  new Paragraph({ children: [new TextRun({ text: t.toUpperCase(), font: FONT, size: 16 })], alignment: AlignmentType.CENTER, spacing: { after: 60 }, keepNext: true })];
const tabNote = t => new Paragraph({ children: runs(t, { size: 15 }), alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, before: 30 } });
function image(file, widthPx) {
  const buf = fs.readFileSync(file); const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  return new Paragraph({ children: [new ImageRun({ type: 'png', data: buf, transformation: { width: widthPx, height: Math.round(widthPx * h / w) } })],
    alignment: AlignmentType.CENTER, spacing: { before: 120 }, keepNext: true });
}
const B = { style: BorderStyle.SINGLE, size: 6, color: '000000' }, NB = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
// table: rows = array of arrays of strings (markup allowed); header rows count; widths in DXA (sum = total)
function table(rows, widths, o = {}) {
  const hdr = o.header ?? 1; const fs_ = o.size || 15; const n = rows.length;
  const trs = rows.map((r, i) => new TableRow({ cantSplit: true, tableHeader: i < hdr, children: r.map((c, j) => {
    const top = i === 0 ? B : NB, bottom = (i === hdr - 1 || i === n - 1) ? B : NB;
    const bold = (o.boldCells || []).some(([a, b]) => a === i && b === j);
    return new TableCell({ width: { size: widths[j], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
      borders: { top, bottom, left: NB, right: NB }, margins: { top: 20, bottom: 20, left: 50, right: 50 },
      shading: (o.shade || []).includes(i) ? { type: ShadingType.CLEAR, fill: 'F2F2F2', color: 'auto' } : undefined,
      children: [new Paragraph({ children: runs(String(c), { size: fs_, bold: i < hdr || bold }), alignment: j === 0 && !o.centerFirst ? AlignmentType.LEFT : AlignmentType.CENTER, spacing: { after: 0 } })] });
  }) }));
  return new Table({ rows: trs, width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths });
}
// boxed algorithm listing
function algorithm(title, lines) {
  const ps = [new Paragraph({ children: runs(title, { size: 16, bold: true }), spacing: { after: 30 } })];
  for (const [ind, t] of lines) ps.push(new Paragraph({ children: runs(t, { size: 16 }), indent: { left: 120 + ind * 220, hanging: 120 }, spacing: { after: 0 } }));
  const W = 4960;
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [W], rows: [new TableRow({ children: [new TableCell({ width: { size: W, type: WidthType.DXA },
    borders: { top: B, bottom: B, left: NB, right: NB }, margins: { top: 60, bottom: 60, left: 60, right: 60 }, children: ps })] })] });
}
// equation: content built with docx Math + right-aligned number via tab
function eq(mathChildren, num) {
  return new Paragraph({ children: [new D.Math({ children: mathChildren }), new TextRun({ text: `\t(${num})`, font: FONT, size: 20 })],
    tabStops: [{ type: D.TabStopType.CENTER, position: 2480 }, { type: D.TabStopType.RIGHT, position: 4960 }], spacing: { before: 60, after: 60 } });
}
const M = {
  r: t => new D.MathRun(t),
  sub: (b, s) => new D.MathSubScript({ children: [new D.MathRun(b)], subScript: [new D.MathRun(s)] }),
  sup: (b, s) => new D.MathSuperScript({ children: [new D.MathRun(b)], superScript: [new D.MathRun(s)] }),
  subsup: (b, s, p) => new D.MathSubSuperScript({ children: [new D.MathRun(b)], subScript: [new D.MathRun(s)], superScript: [new D.MathRun(p)] }),
  supc: (ch, s) => new D.MathSuperScript({ children: ch, superScript: [new D.MathRun(s)] }),
  frac: (n, d) => new D.MathFraction({ numerator: n, denominator: d }),
  sum: (sub, ch) => new D.MathSum({ children: ch, subScript: [new D.MathRun(sub)] }),
  paren: ch => new D.MathRoundBrackets({ children: ch }),
  sq: ch => new D.MathSquareBrackets({ children: ch }),
};
function footer() {
  return new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16 })] })] });
}
const PAGE = { size: { width: 11906, height: 16838 }, margin: { top: 1134, right: 850, bottom: 1134, left: 850, header: 567, footer: 567 } };
function section(children, cols, first = false) {
  return { properties: { page: PAGE, type: first ? SectionType.NEXT_PAGE : SectionType.CONTINUOUS, column: cols === 2 ? { count: 2, space: 285, equalWidth: true } : { count: 1 } },
    footers: { default: footer() }, children };
}
function refList() {
  return citeOrder.map((k, i) => new Paragraph({ children: runs(`[${i + 1}]\t` + REFS[k], { size: 16 }), alignment: AlignmentType.JUSTIFIED, indent: { left: 360, hanging: 360 }, spacing: { after: 20 } }));
}
module.exports = { D, FONT, runs, body, h1, h2, h3, item, caption, tabTitle, tabNote, image, table, algorithm, eq, M, section, refList, citeOrder, REFS, TextRun, Paragraph, AlignmentType };
