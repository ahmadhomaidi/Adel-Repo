"""Check that ADELSentR2 without mitigation reproduces adel_core.ADELSent exactly (labels, weights, test predictions)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
from common import make_student, outer_splits
from adel_core import ADELSent
from adel_r2 import ADELSentR2
make = make_student(sys.argv[1] if len(sys.argv) > 1 else 'hybrid')
tr, te = outer_splits(0)[0]; trt = [D.texts[i] for i in tr]; tet = [D.texts[i] for i in te]
a = ADELSent(make, rounds=3, seed=0, aug_pool=D.POOL, version=2).fit(trt, D.Q[tr], D.stars[tr])
b = ADELSentR2(make, rounds=3, seed=0, aug_pool=D.POOL, version=2).fit(trt, D.Q[tr], D.stars[tr])
print('labels equal', np.allclose(a.Y_final, b.Y_final), 'weights equal', np.allclose(a.w_final, b.w_final),
      'test preds equal', np.array_equal(a.predict_proba(tet).argmax(1), b.predict_proba(tet).argmax(1)))
