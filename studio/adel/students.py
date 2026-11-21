"""Student models. Semua menerima target lunak Y (n x 3) + bobot sampel w."""
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from .prep import normalize

K = 3

def _expand(Y, w):
    """soft-label -> replikasi per kelas dengan bobot (setara CE dengan target lunak)."""
    rows, labs, ws = [], [], []
    for i in range(len(Y)):
        for c in range(K):
            if Y[i, c] > 1e-3:
                rows.append(i); labs.append(c); ws.append(w[i] * Y[i, c])
    return np.array(rows), np.array(labs), np.array(ws)

class TfidfLR:
    """TF-IDF kata (1-2) + karakter (2-5, char_wb) -> Logistic Regression."""
    def __init__(self, C=4.0):
        self.C = C
    def _feat(self, texts, fit=False):
        t = [normalize(x) for x in texts]
        if fit:
            self.vw = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
            self.vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True)
            return hstack([self.vw.fit_transform(t), self.vc.fit_transform(t)]).tocsr()
        return hstack([self.vw.transform(t), self.vc.transform(t)]).tocsr()
    def fit(self, texts, Y, w):
        X = self._feat(texts, fit=True)
        r, l, ww = _expand(np.asarray(Y), np.asarray(w))
        self.m = LogisticRegression(C=self.C, max_iter=3000)
        self.m.fit(X[r], l, sample_weight=ww)
        self.cls = self.m.classes_
        return self
    def predict_proba(self, texts):
        p = self.m.predict_proba(self._feat(texts))
        out = np.full((len(texts), K), 1e-6); out[:, self.cls] = p
        return out / out.sum(1, keepdims=True)

class EmbLR:
    """Embedding IndoBERT beku (mean-pool, dicache) + Logistic Regression."""
    def __init__(self, embedder, C=1.0):
        self.emb, self.C = embedder, C
    def fit(self, texts, Y, w):
        X = self.emb(texts); r, l, ww = _expand(np.asarray(Y), np.asarray(w))
        self.m = LogisticRegression(C=self.C, max_iter=5000); self.m.fit(X[r], l, sample_weight=ww)
        self.cls = self.m.classes_; return self
    def predict_proba(self, texts):
        p = self.m.predict_proba(self.emb(texts))
        out = np.full((len(texts), K), 1e-6); out[:, self.cls] = p
        return out / out.sum(1, keepdims=True)

class HybridLR:
    """Gabungan TF-IDF + embedding IndoBERT (late fusion: rata-rata probabilitas)."""
    def __init__(self, embedder):
        self.a, self.b = TfidfLR(), EmbLR(embedder)
    def fit(self, texts, Y, w):
        self.a.fit(texts, Y, w); self.b.fit(texts, Y, w); return self
    def predict_proba(self, texts):
        return (self.a.predict_proba(texts) + self.b.predict_proba(texts)) / 2
