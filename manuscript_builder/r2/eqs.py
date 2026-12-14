from docxlib import *
from docx.oxml.ns import qn
def sub_i(x, s='i'): return msub([mr(x)], [mr(s)])
def eq7():
    return m('oMath', sub_i('y'), mr('←'), mparen(mr('1−η')), sub_i('y'), mr('+η'),
             mfrac([sub_i('p'), mr('⊙'), sub_i('π')], [msum([mr('k')], [msub([mr('p')], [mr('ik')]), msub([mr('π')], [mr('ik')])])]),
             mr(',  if ', nor=True), sub_i('S'), mr('=1'))
def eq8():
    return m('oMath', sub_i('w'), mr('='), mfunc('min', mparen(msup([mparen(mr('1+'), sub_i('E'))], [mr('γ')]), mr(', '), msub([mr('w')], [mr('max', nor=True)]))),
             mr(',  if ', nor=True), sub_i('S'), mr('=0'))
def eq9():
    return m('oMath', sub_i('w'), mr('='), sub_i('c'), mr('·'), mfunc('exp', mparen(mr('−'), sub_i('E'))), mr(',  if ', nor=True), sub_i('S'), mr('=1'))
def eq10():
    L = m('sSubSup', m('e', mr('w')), m('sub', mr('i')), m('sup', mr('′')))
    inner = mparen(mr('−'), msum([mr('k')], [msub([mr('y')], [mr('ik')]), mfunc('log', msub([mr('p')], [mr('θ')]), mparen(mr('k'), mr(' ∣ '), sub_i('x')))]))
    return m('oMath', mr('ℒ', sty='p'), mparen(mr('θ')), mr('='),
             mfrac([msum([mr('i')], [L, inner])], [msum([mr('i')], [m('sSubSup', m('e', mr('w')), m('sub', mr('i')), m('sup', mr('′')))])]))
def put(p, om):
    old = p._p.find(qn('m:oMath'))
    if old is None:
        mp = p._p.find(qn('m:oMathPara')); old = mp
    old.addprevious(om); old.getparent().remove(old)
