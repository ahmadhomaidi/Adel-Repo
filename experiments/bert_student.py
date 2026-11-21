"""IndoBERT fine-tuning student (indobenchmark/indobert-base-p1) with soft targets + sample weights,
and a two-network Co-teaching variant (Han et al., 2018) for the neural baseline."""
import os, torch, numpy as np, random
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()
torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 2)))
PATH = os.environ.get('INDOBERT_BASE', 'indobenchmark/indobert-base-p1')
_tok = AutoTokenizer.from_pretrained(PATH)
HP = dict(epochs=3, bs=16, lr=3e-5, max_len=64, weight_decay=.01, warmup=.1, grad_clip=1.0)

def _new(seed):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    m = AutoModelForSequenceClassification.from_pretrained(PATH, num_labels=3)
    return m

def _opt(m, steps, lr):
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=HP['weight_decay'])
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / (HP['warmup'] * steps)) * max(0., 1 - s / steps))
    return opt, sch

def _enc(tt, L): return _tok(list(tt), padding=True, truncation=True, max_length=L, return_tensors='pt')

class BertFT:
    def __init__(self, epochs=HP['epochs'], bs=HP['bs'], lr=HP['lr'], max_len=HP['max_len'], seed=0):
        self.epochs, self.bs, self.lr, self.max_len, self.seed = epochs, bs, lr, max_len, seed
    def fit(self, texts, Y, w):
        self.m = _new(self.seed); n = len(texts)
        steps = self.epochs * ((n + self.bs - 1) // self.bs); opt, sch = _opt(self.m, steps, self.lr)
        Y = torch.tensor(np.asarray(Y), dtype=torch.float); W = torch.tensor(np.asarray(w), dtype=torch.float)
        rs = np.random.RandomState(self.seed); self.m.train()
        for ep in range(self.epochs):
            idx = rs.permutation(n)
            for i in range(0, n, self.bs):
                b = idx[i:i + self.bs]
                logp = torch.log_softmax(self.m(**_enc([texts[j] for j in b], self.max_len)).logits, -1)
                loss = (-(Y[b] * logp).sum(1) * W[b]).sum() / W[b].sum()
                loss.backward(); torch.nn.utils.clip_grad_norm_(self.m.parameters(), HP['grad_clip'])
                opt.step(); sch.step(); opt.zero_grad()
        self.m.eval(); return self
    def predict_proba(self, texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                out.append(torch.softmax(self.m(**_enc(texts[i:i + 64], self.max_len)).logits, -1).numpy())
        return np.vstack(out)

class CoTeachingBert:
    """Two IndoBERT networks; in every mini-batch each network selects its (1-R(t)) smallest-loss samples,
    which are used to update the *peer* network. R(t) ramps linearly to tau over the first epoch."""
    def __init__(self, tau, seed=0, epochs=HP['epochs'], bs=HP['bs'], lr=HP['lr'], max_len=HP['max_len']):
        self.tau, self.seed, self.epochs, self.bs, self.lr, self.max_len = tau, seed, epochs, bs, lr, max_len
    def fit(self, texts, Y, w):
        n = len(texts); nb = (n + self.bs - 1) // self.bs; steps = self.epochs * nb
        self.nets = [_new(self.seed), _new(self.seed + 1000)]
        opts = [_opt(m, steps, self.lr) for m in self.nets]
        Y = torch.tensor(np.asarray(Y), dtype=torch.float); W = torch.tensor(np.asarray(w), dtype=torch.float)
        rs = np.random.RandomState(self.seed); t = 0
        for m in self.nets: m.train()
        for ep in range(self.epochs):
            idx = rs.permutation(n)
            for i in range(0, n, self.bs):
                b = idx[i:i + self.bs]; enc = _enc([texts[j] for j in b], self.max_len)
                rate = self.tau * min(1.0, t / nb); t += 1
                losses = [-(Y[b] * torch.log_softmax(m(**enc).logits, -1)).sum(1) for m in self.nets]
                keep = max(1, int(round((1 - rate) * len(b))))
                sel = [torch.argsort(l.detach())[:keep] for l in losses]
                for j in (0, 1):                                 # net j is updated on peer's selection
                    s = sel[1 - j]
                    loss = (losses[j][s] * W[b][s]).sum() / W[b][s].sum()
                    loss.backward(); torch.nn.utils.clip_grad_norm_(self.nets[j].parameters(), HP['grad_clip'])
                    opts[j][0].step(); opts[j][1].step(); opts[j][0].zero_grad()
        for m in self.nets: m.eval()
        return self
    def predict_proba(self, texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                enc = _enc(texts[i:i + 64], self.max_len)
                out.append(np.mean([torch.softmax(m(**enc).logits, -1).numpy() for m in self.nets], 0))
        return np.vstack(out)
