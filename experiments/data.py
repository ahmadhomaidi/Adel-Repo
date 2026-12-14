"""Shared data, augmentation pool, test-time perturbation variants and a disk-backed embedding cache."""
import os, re, random, pickle, numpy as np, pandas as pd
from adel_core import C2I, perturb, perturb_test

HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(HERE, '..', 'data', 'adel_sent_dataset_gold.csv'))
texts = d.text.tolist(); stars = d.star.values.astype(int)
Q = d[['p_pos', 'p_neu', 'p_neg']].values
gold = d.label_gold.map(C2I).values
a1 = d.gold_a1.map(C2I).values; a2 = d.gold_a2.map(C2I).values
N = len(texts)

# ---- training augmentation pool (label-free; 4 variants/text, fixed seed) ----
_r = random.Random(42)
POOL = {t: [perturb(t, _r) for _ in range(4)] for t in texts}

# ---- extended test perturbations ----
NEUTRAL_EMOJI = ['🙏', '😅', '🤔', '📱', '👉', '⏳', '🏫']
CODEMIX = {'aplikasi': ['app', 'apps'], 'bagus': ['good'], 'sangat': ['very'], 'lambat': ['slow'], 'lemot': ['lag', 'slow'],
           'tidak bisa': ["can't", 'cannot'], 'masuk': ['login'], 'bayar': ['payment', 'pay'], 'pembayaran': ['payment'],
           'mantap': ['nice', 'great'], 'tolong': ['please', 'pls'], 'terima kasih': ['thanks', 'thank you'],
           'kecewa': ['disappointed'], 'membantu': ['helpful'], 'mudah': ['easy'], 'susah': ['hard', 'difficult'],
           'gagal': ['failed'], 'buka': ['open'], 'perbarui': ['update'], 'mohon': ['please'], 'cepat': ['fast'],
           'baik': ['good'], 'semoga': ['hopefully'], 'masalah': ['problem', 'issue'], 'akun': ['account']}
REGIONAL = {'tidak': ['ndak', 'ora', 'mboten'], 'sangat': ['pol'], 'bagus': ['apik'], 'mantap': ['josss', 'joss'],
            'bisa': ['iso', 'saget'], 'sudah': ['wis', 'uwes'], 'belum': ['durung', 'dereng'], 'saya': ['kulo', 'gue'],
            'kenapa': ['kok', 'ngapa'], 'terima kasih': ['matur nuwun', 'suwun'], 'banget': ['pol', 'puol'],
            'tolong': ['tulung'], 'ini': ['iki'], 'itu': ['iku'], 'apa': ['opo'], 'juga': ['pisan']}

def _lex_sub(text, lex, rng, p=.7):
    t = text
    for f, rep in lex.items():
        if re.search(r'\b' + f + r'\b', t, flags=re.I) and rng.random() < p:
            t = re.sub(r'\b' + f + r'\b', rng.choice(rep), t, flags=re.I)
    return t

def perturb_emoji(text, rng):
    ws = text.split()
    for _ in range(rng.randint(1, 3)):
        ws.insert(rng.randint(0, len(ws)), rng.choice(NEUTRAL_EMOJI))
    return ' '.join(ws)

TEST_OPS = {
    'typo':     lambda t, r: perturb_test(t, r),           # vowel deletion / swap / caps / elongation (original)
    'emoji':    perturb_emoji,                             # neutral emoji insertion
    'codemix':  lambda t, r: _lex_sub(t, CODEMIX, r),      # Indonesian-English code-mixing
    'regional': lambda t, r: _lex_sub(t, REGIONAL, r),     # Javanese / colloquial regional variants
}
TEST_VARIANTS = {op: [f(t, random.Random(7919 * i + j)) for i, t in enumerate(texts)]
                 for j, (op, f) in enumerate(TEST_OPS.items())}
TEST_VARIANTS['clean'] = list(texts)

def changed_frac(op):
    return float(np.mean([a != b for a, b in zip(TEST_VARIANTS[op], texts)]))

# ---- disk-backed frozen IndoBERT embedder ----
_CACHE_F = os.path.join(HERE, 'emb_cache.pkl')
def get_cached_embedder():
    cache = pickle.load(open(_CACHE_F, 'rb')) if os.path.exists(_CACHE_F) else {}
    _npz = os.path.join(HERE, 'emb_cache_r2.npz')
    if not cache and os.path.exists(_npz):                # released frozen-embedding cache (revision 2)
        X = np.load(_npz)['X']; T_ = __import__('json').load(open(os.path.join(HERE, 'emb_cache_r2_texts.json'), encoding='utf-8'))
        cache = dict(zip(T_, X))
    state = {'model': None}
    def emb(tt):
        new = [t for t in dict.fromkeys(tt) if t not in cache]
        if new:
            import torch
            from transformers import AutoTokenizer, AutoModel
            if state['model'] is None:
                state['tok'] = AutoTokenizer.from_pretrained(os.environ.get('INDOBERT_BASE', 'indobenchmark/indobert-base-p1'))
                state['model'] = AutoModel.from_pretrained(os.environ.get('INDOBERT_BASE', 'indobenchmark/indobert-base-p1')).eval()
            tok, m = state['tok'], state['model']
            with torch.no_grad():
                for i in range(0, len(new), 32):
                    b = tok(new[i:i + 32], padding=True, truncation=True, max_length=128, return_tensors='pt')
                    h = m(**b).last_hidden_state; msk = b['attention_mask'].unsqueeze(-1).float()
                    v = ((h * msk).sum(1) / msk.sum(1)).numpy()
                    for t, x in zip(new[i:i + 32], v): cache[t] = x
        return np.vstack([cache[t] for t in tt])
    emb.cache = cache
    emb.save = lambda: pickle.dump(cache, open(_CACHE_F, 'wb'))
    return emb

def all_texts_for_cache():
    out = list(texts) + [a for v in POOL.values() for a in v]
    for op, v in TEST_VARIANTS.items(): out += v
    return list(dict.fromkeys(out))

if __name__ == '__main__':
    for op in TEST_OPS: print(op, 'changed', round(changed_frac(op), 3), '|', TEST_VARIANTS[op][5][:100])
    E = get_cached_embedder(); allt = all_texts_for_cache(); print('to embed', len(allt), flush=True)
    import time; t0 = time.time(); E(allt); E.save(); print('embedded in', round(time.time() - t0, 1), 's')
