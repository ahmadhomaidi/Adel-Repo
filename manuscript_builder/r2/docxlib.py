"""Helpers for editing the JOIV manuscript in place (python-docx + raw OOXML)."""
import copy, re
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

MARK = {'on': True}            # yellow highlight for revised text in the marked version
M_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/math'


def _hl(rpr):
    if not MARK['on']: return
    for h in rpr.findall(qn('w:highlight')): rpr.remove(h)
    h = OxmlElement('w:highlight'); h.set(qn('w:val'), 'yellow')
    # keep schema order loosely: highlight before vertAlign/lang is fine for Word/LibreOffice
    rpr.append(h)


def _set_flag(rpr, tag, on):
    for e in rpr.findall(qn(tag)): rpr.remove(e)
    if on:
        e = OxmlElement(tag); rpr.append(e)


def _vert(rpr, val):
    for e in rpr.findall(qn('w:vertAlign')): rpr.remove(e)
    if val:
        e = OxmlElement('w:vertAlign'); e.set(qn('w:val'), val); rpr.append(e)


TOKEN = re.compile(r'(\*\*.+?\*\*|\*.+?\*|_\{.+?\}|\^\{.+?\})')


def make_runs(text, base_rpr, mark=True, bold=None):
    """Return a list of w:r elements for `text` with mini-markup: *italic*, **bold**, _{sub}, ^{sup}."""
    out = []
    for part in TOKEN.split(text):
        if not part: continue
        it = bd = False; va = None; s = part
        if part.startswith('**') and part.endswith('**'): bd, s = True, part[2:-2]
        elif part.startswith('*') and part.endswith('*') and len(part) > 2: it, s = True, part[1:-1]
        elif part.startswith('_{'): va, s = 'subscript', part[2:-1]
        elif part.startswith('^{'): va, s = 'superscript', part[2:-1]
        r = OxmlElement('w:r')
        rpr = copy.deepcopy(base_rpr) if base_rpr is not None else OxmlElement('w:rPr')
        _set_flag(rpr, 'w:i', it); _set_flag(rpr, 'w:iCs', it)
        if bold is not None or bd: _set_flag(rpr, 'w:b', bool(bd or bold)); _set_flag(rpr, 'w:bCs', bool(bd or bold))
        _vert(rpr, va)
        if mark: _hl(rpr)
        r.append(rpr)
        t = OxmlElement('w:t'); t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve'); t.text = s; r.append(t)
        out.append(r)
    return out


def run_rpr(p, idx=0):
    rs = p._p.findall(qn('w:r'))
    for r in rs[idx:]:
        rp = r.find(qn('w:rPr'))
        if rp is not None: return copy.deepcopy(rp)
    return OxmlElement('w:rPr')


def replace_par(p, text, keep_runs=0, rpr_from=None, mark=True, bold=None):
    """Replace a paragraph's content (after the first `keep_runs` runs) by `text` (mini-markup)."""
    rs = p._p.findall(qn('w:r'))
    base = run_rpr(p, rpr_from if rpr_from is not None else keep_runs)
    for r in rs[keep_runs:]: p._p.remove(r)
    for e in list(p._p):
        if e.tag in (qn('w:hyperlink'), qn('w:fldSimple'), qn('w:bookmarkStart'), qn('w:bookmarkEnd'), qn('w:proofErr')): p._p.remove(e)
    for r in make_runs(text, base, mark, bold): p._p.append(r)


def append_text(p, text, mark=True, rpr_idx=-1):
    rs = p._p.findall(qn('w:r')); base = copy.deepcopy(rs[rpr_idx].find(qn('w:rPr'))) if rs and rs[rpr_idx].find(qn('w:rPr')) is not None else OxmlElement('w:rPr')
    _vert(base, None)
    for r in make_runs(text, base, mark): p._p.append(r)


def insert_par_after(anchor_el, template_p, text, mark=True, bold=None, align=None, rpr_idx=0):
    """Insert a new paragraph after element `anchor_el`, copying pPr and first-run rPr of template paragraph."""
    newp = OxmlElement('w:p')
    ppr = template_p._p.find(qn('w:pPr'))
    if ppr is not None: newp.append(copy.deepcopy(ppr))
    if align is not None:
        pp = newp.find(qn('w:pPr'))
        if pp is None: pp = OxmlElement('w:pPr'); newp.insert(0, pp)
        for j in pp.findall(qn('w:jc')): pp.remove(j)
        jc = OxmlElement('w:jc'); jc.set(qn('w:val'), align); pp.append(jc)
    base = run_rpr(template_p, rpr_idx)
    for r in make_runs(text, base, mark, bold): newp.append(r)
    anchor_el.addnext(newp)
    return newp


def replace_in_runs(doc_el, old, new, mark=True, count=None):
    """Replace `old` by `new` inside single w:t elements anywhere below doc_el. Returns number of replacements."""
    n = 0
    for t in doc_el.iter(qn('w:t')):
        if t.text and old in t.text:
            t.text = t.text.replace(old, new); n += 1
            if mark:
                r = t.getparent(); rpr = r.find(qn('w:rPr'))
                if rpr is None: rpr = OxmlElement('w:rPr'); r.insert(0, rpr)
                _hl(rpr)
            if count and n >= count: break
    return n


def para_text_replace(p, old, new, mark=True):
    """Replace text that may span several runs of ONE paragraph: merges the runs that hold `old`."""
    rs = [r for r in p._p.iter(qn('w:r')) if r.find(qn('w:t')) is not None]
    full = ''.join(r.find(qn('w:t')).text or '' for r in rs)
    k = full.find(old)
    if k < 0: return False
    pos = 0; first = None
    for r in rs:
        t = r.find(qn('w:t')); s = t.text or ''; a, b = pos, pos + len(s); pos = b
        if b <= k or a >= k + len(old): continue
        lo, hi = max(k, a) - a, min(k + len(old), b) - a
        if first is None:
            first = r; t.text = s[:lo] + '\uE000' + s[hi:]
        else:
            t.text = s[:lo] + s[hi:]
    t = first.find(qn('w:t')); pre, post = t.text.split('\uE000')
    t.text = pre; t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    rpr = first.find(qn('w:rPr')); base = copy.deepcopy(rpr) if rpr is not None else OxmlElement('w:rPr')
    newruns = make_runs(new, base, mark)
    tail = OxmlElement('w:r'); tail.append(copy.deepcopy(base)); tt = OxmlElement('w:t'); tt.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve'); tt.text = post; tail.append(tt)
    anchor = first
    for nr in newruns + [tail]: anchor.addnext(nr); anchor = nr
    return True


# ---------------- tables ----------------
def build_table(template_tbl, rows, widths, header_rows=1, font_half_pts=14, bold_cells=(), align_first_left=True, mark=True):
    """Clone the table properties of `template_tbl` and build a new w:tbl with `rows` (list of lists of str)."""
    tbl = OxmlElement('w:tbl')
    tblpr = copy.deepcopy(template_tbl.find(qn('w:tblPr'))); tbl.append(tblpr)
    for e in tblpr.findall(qn('w:tblW')): tblpr.remove(e)
    tw = OxmlElement('w:tblW'); tw.set(qn('w:w'), str(sum(widths))); tw.set(qn('w:type'), 'dxa'); tblpr.insert(0, tw)
    grid = OxmlElement('w:tblGrid')
    for w in widths:
        g = OxmlElement('w:gridCol'); g.set(qn('w:w'), str(w)); grid.append(g)
    tbl.append(grid)
    tpl_rows = template_tbl.findall(qn('w:tr'))
    hdr_tc = tpl_rows[0].findall(qn('w:tc'))[0]; body_tc = tpl_rows[1].findall(qn('w:tc'))[-1]
    last_tc = tpl_rows[-1].findall(qn('w:tc'))[-1]
    for ri, row in enumerate(rows):
        tr = OxmlElement('w:tr')
        src_tr = tpl_rows[0] if ri < header_rows else (tpl_rows[-1] if ri == len(rows) - 1 else tpl_rows[1])
        trpr = src_tr.find(qn('w:trPr'))
        if trpr is not None: tr.append(copy.deepcopy(trpr))
        src_tc = hdr_tc if ri < header_rows else (last_tc if ri == len(rows) - 1 else body_tc)
        for ci, txt in enumerate(row):
            tc = OxmlElement('w:tc')
            tcpr = copy.deepcopy(src_tc.find(qn('w:tcPr'))) if src_tc.find(qn('w:tcPr')) is not None else OxmlElement('w:tcPr')
            for e in tcpr.findall(qn('w:tcW')): tcpr.remove(e)
            for e in tcpr.findall(qn('w:gridSpan')) + tcpr.findall(qn('w:vMerge')): tcpr.remove(e)
            w = OxmlElement('w:tcW'); w.set(qn('w:w'), str(widths[ci])); w.set(qn('w:type'), 'dxa'); tcpr.insert(0, w)
            tc.append(tcpr)
            sp = src_tc.find(qn('w:p'))
            p = OxmlElement('w:p'); ppr = copy.deepcopy(sp.find(qn('w:pPr'))) if sp is not None and sp.find(qn('w:pPr')) is not None else OxmlElement('w:pPr')
            for j in ppr.findall(qn('w:jc')): ppr.remove(j)
            jc = OxmlElement('w:jc'); jc.set(qn('w:val'), 'left' if (ci == 0 and align_first_left and ri >= header_rows) else 'center'); ppr.append(jc)
            p.append(ppr)
            rpr = OxmlElement('w:rPr')
            f = OxmlElement('w:rFonts'); f.set(qn('w:ascii'), 'Times New Roman'); f.set(qn('w:hAnsi'), 'Times New Roman'); rpr.append(f)
            if ri < header_rows or (ri, ci) in bold_cells: rpr.append(OxmlElement('w:b'))
            sz = OxmlElement('w:sz'); sz.set(qn('w:val'), str(font_half_pts)); rpr.append(sz)
            sz = OxmlElement('w:szCs'); sz.set(qn('w:val'), str(font_half_pts)); rpr.append(sz)
            for r in make_runs(txt, rpr, mark): p.append(r)
            tc.append(p); tr.append(tc)
        tbl.append(tr)
    return tbl


# ---------------- OMML ----------------
def m(tag, *kids, **attrs):
    e = OxmlElement('m:' + tag)
    for k, v in attrs.items(): e.set(qn('m:' + k), v)
    for c in kids: e.append(c)
    return e


def mr(text, sty=None, nor=False):
    r = OxmlElement('m:r')
    if sty or nor:
        rp = OxmlElement('m:rPr')
        if nor: rp.append(OxmlElement('m:nor'))
        if sty: s = OxmlElement('m:sty'); s.set(qn('m:val'), sty); rp.append(s)
        r.append(rp)
    wr = OxmlElement('w:rPr'); f = OxmlElement('w:rFonts'); f.set(qn('w:ascii'), 'Cambria Math'); f.set(qn('w:hAnsi'), 'Cambria Math'); wr.append(f)
    sz = OxmlElement('w:sz'); sz.set(qn('w:val'), '20'); wr.append(sz); r.append(wr)
    t = OxmlElement('m:t'); t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve'); t.text = text; r.append(t)
    return r


def msub(base, sub): return m('sSub', m('e', *base), m('sub', *sub))
def msup(base, sup): return m('sSup', m('e', *base), m('sup', *sup))
def msubsup(base, sub, sup): return m('sSubSup', m('e', *base), m('sub', *sub), m('sup', *sup))
def mfrac(num, den): return m('f', m('num', *num), m('den', *den))
def msum(sub, body):
    pr = m('naryPr', m('chr', val='∑'), m('limLoc', val='undOvr'), m('supHide', val='1'))
    return m('nary', pr, m('sub', *sub), m('sup'), m('e', *body))
def mparen(*kids, beg='(', end=')'):
    return m('d', m('dPr', m('begChr', val=beg), m('endChr', val=end)), m('e', *kids))
def mfunc(name, *arg):
    return m('func', m('fName', mr(name, nor=True)), m('e', *arg))
