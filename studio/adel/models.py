"""Model IndoBERT: teacher pelabel (penelitian sebelumnya), embedder beku, dan student fine-tune.
Model dimuat dengan ID HuggingFace atau path lokal. Bila model sudah ada di cache (~/.cache/huggingface/hub),
aplikasi berjalan offline."""
import os, random
import numpy as np
import torch

DEFAULT_TEACHER = os.environ.get('ADEL_TEACHER', 'mdhugol/indonesia-bert-sentiment-classification')
DEFAULT_BASE = os.environ.get('ADEL_BASE', 'indobenchmark/indobert-base-p1')
CLASSES = ['positive', 'neutral', 'negative']
# pemetaan label mdhugol (model card): LABEL_0 = positive, LABEL_1 = neutral, LABEL_2 = negative
MDHUGOL_MAP = {0: 'positive', 1: 'neutral', 2: 'negative'}


def _load(cls, name, **kw):
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    try:
        return cls.from_pretrained(name, local_files_only=True, **kw)
    except Exception:
        return cls.from_pretrained(name, **kw)


def load_tokenizer(name):
    from transformers import AutoTokenizer
    return _load(AutoTokenizer, name)


def infer_label_map(model, name):
    """Cari pemetaan indeks-output -> {positive, neutral, negative}."""
    id2 = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    m = {}
    for i, lab in id2.items():
        if lab.startswith('pos'): m[i] = 'positive'
        elif lab.startswith('neg'): m[i] = 'negative'
        elif lab.startswith('neu'): m[i] = 'neutral'
    if len(set(m.values())) == 3:
        return m
    if 'mdhugol' in name or model.config.num_labels == 3:
        return dict(MDHUGOL_MAP)
    raise ValueError(f'Tidak bisa memetakan label model: {id2}')


class Teacher:
    def __init__(self, name=DEFAULT_TEACHER, label_map=None, max_len=128):
        from transformers import AutoModelForSequenceClassification
        self.name, self.max_len = name, max_len
        self.tok = load_tokenizer(name)
        self.model = _load(AutoModelForSequenceClassification, name).eval()
        self.label_map = label_map or infer_label_map(self.model, name)
        # urutan kolom output -> urutan CLASSES
        inv = {v: k for k, v in self.label_map.items()}
        self.order = [inv[c] for c in CLASSES]

    def predict_proba(self, texts, bs=32, progress=None):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                b = self.tok(list(texts[i:i + bs]), padding=True, truncation=True, max_length=self.max_len, return_tensors='pt')
                p = torch.softmax(self.model(**b).logits, -1).numpy()
                out.append(p[:, self.order])
                if progress: progress(min(1.0, (i + bs) / len(texts)))
        return np.vstack(out) if out else np.zeros((0, 3))


class Embedder:
    """Mean-pooling embedding IndoBERT beku, dengan cache per teks."""
    def __init__(self, name=DEFAULT_BASE, max_len=128):
        from transformers import AutoModel
        self.tok = load_tokenizer(name)
        self.model = _load(AutoModel, name).eval()
        self.max_len, self.cache = max_len, {}

    def __call__(self, texts, progress=None):
        new = [t for t in dict.fromkeys(texts) if t not in self.cache]
        with torch.no_grad():
            for i in range(0, len(new), 32):
                chunk = new[i:i + 32]
                b = self.tok(chunk, padding=True, truncation=True, max_length=self.max_len, return_tensors='pt')
                h = self.model(**b).last_hidden_state
                msk = b['attention_mask'].unsqueeze(-1).float()
                v = ((h * msk).sum(1) / msk.sum(1)).numpy()
                for t, x in zip(chunk, v): self.cache[t] = x
                if progress: progress(min(1.0, (i + 32) / max(1, len(new))))
        return np.vstack([self.cache[t] for t in texts])


class BertFT:
    """Student IndoBERT fine-tune dengan target lunak + bobot sampel (lambat di CPU)."""
    def __init__(self, name=DEFAULT_BASE, epochs=3, bs=16, lr=3e-5, max_len=64, seed=0, progress=None):
        self.name, self.epochs, self.bs, self.lr, self.max_len, self.seed, self.progress = name, epochs, bs, lr, max_len, seed, progress

    def fit(self, texts, Y, w):
        from transformers import AutoModelForSequenceClassification
        torch.manual_seed(self.seed); random.seed(self.seed); np.random.seed(self.seed)
        self.tok = load_tokenizer(self.name)
        self.m = _load(AutoModelForSequenceClassification, self.name, num_labels=3, ignore_mismatched_sizes=True)
        opt = torch.optim.AdamW(self.m.parameters(), lr=self.lr, weight_decay=.01)
        n = len(texts); per = (n + self.bs - 1) // self.bs; steps = self.epochs * per
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / (.1 * steps)) * max(0., 1 - s / steps))
        Y = torch.tensor(np.asarray(Y), dtype=torch.float); W = torch.tensor(np.asarray(w), dtype=torch.float)
        self.m.train(); step = 0
        for ep in range(self.epochs):
            idx = np.random.permutation(n)
            for i in range(0, n, self.bs):
                b = idx[i:i + self.bs]
                enc = self.tok([texts[j] for j in b], padding=True, truncation=True, max_length=self.max_len, return_tensors='pt')
                logp = torch.log_softmax(self.m(**enc).logits, -1)
                loss = (-(Y[b] * logp).sum(1) * W[b]).sum() / W[b].sum()
                loss.backward(); torch.nn.utils.clip_grad_norm_(self.m.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad(); step += 1
                if self.progress: self.progress(step / steps)
        self.m.eval(); return self

    def predict_proba(self, texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                enc = self.tok(list(texts[i:i + 64]), padding=True, truncation=True, max_length=self.max_len, return_tensors='pt')
                out.append(torch.softmax(self.m(**enc).logits, -1).numpy())
        return np.vstack(out)
