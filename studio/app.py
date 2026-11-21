"""
ADEL-Sent Studio — Adaptive Error-Driven Learning for Robust Indonesian Sentiment Analysis
Aplikasi Streamlit langkah demi langkah: unggah dataset → preprocessing → pelabelan otomatis IndoBERT →
label referensi (opsional) → ADEL-Sent → evaluasi → hasil akhir & prediksi.

Jalankan:  streamlit run app.py
"""
import io, json, pickle, random, time, zipfile
from pathlib import Path
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from adel.core import ADELSent, CLASSES, perturb, perturb_test
from adel.evaluate import run_cv, paired_test, C2I
from adel.io_utils import read_any, guess_columns, excel_sheets
from adel.models import Teacher, Embedder, BertFT, DEFAULT_TEACHER, DEFAULT_BASE
from adel.prep import normalize, light, SLANG
from adel.students import TfidfLR, EmbLR, HybridLR

st.set_page_config(page_title='ADEL-Sent Studio', page_icon='🧭', layout='wide')

# ------------------------------------------------------------------ gaya & warna
LABEL_ID = {'positive': 'Positif', 'neutral': 'Netral', 'negative': 'Negatif'}
ID_LABEL = {v: k for k, v in LABEL_ID.items()}
CLS_COLORS = alt.Scale(domain=['Positif', 'Netral', 'Negatif'], range=['#2a78d6', '#8c8b86', '#eb6834'])
MODEL_COLORS = alt.Scale(domain=['Teacher IndoBERT', 'Baseline (silver-hard)', 'ADEL-Sent'],
                         range=['#8c8b86', '#eb6834', '#2a78d6'])
st.markdown("""
<style>
.step-cap {font-size:0.85rem; color:var(--text-color); opacity:.7; margin-top:-0.6rem}
div[data-testid="stMetricValue"] {font-size:1.6rem}
</style>""", unsafe_allow_html=True)

STEPS = ['1. Unggah dataset', '2. Preprocessing', '3. Pelabelan IndoBERT', '4. Label referensi (opsional)',
         '5. ADEL-Sent', '6. Evaluasi', '7. Hasil akhir']
S = st.session_state
S.setdefault('step', 0)


def done(i):
    return {0: 'raw_df' in S and S.get('text_col') is not None, 1: 'data' in S, 2: 'Q' in S,
            3: S.get('ref_done', False), 4: 'adel' in S, 5: 'eval' in S, 6: 'final' in S}[i]


def ready(i):
    need = {0: [], 1: [0], 2: [1], 3: [2], 4: [2], 5: [2], 6: [4]}[i]
    return all(done(j) for j in need)


def goto(i):
    S.step = i
    S.nav = STEPS[i]


def next_button(i, label='Lanjut ke langkah berikutnya ▶'):
    if i + 1 < len(STEPS):
        st.button(label, type='primary', on_click=goto, args=(i + 1,), disabled=not done(i) and i != 3,
                  key=f'next_{i}')


def reset_from(i):
    """Hapus hasil langkah i dan setelahnya (saat input berubah)."""
    keys = {1: ['data'], 2: ['Q'], 3: ['ref', 'ref_done'], 4: ['adel'], 5: ['eval'], 6: ['final']}
    for j in range(i, 7):
        for k in keys.get(j, []):
            S.pop(k, None)


def dist_chart(series, title):
    d = series.map(LABEL_ID).value_counts().rename_axis('Label').reset_index(name='Jumlah')
    return alt.Chart(d, title=title).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=42).encode(
        x=alt.X('Label:N', sort=['Positif', 'Netral', 'Negatif'], title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y('Jumlah:Q', title='Jumlah ulasan'),
        color=alt.Color('Label:N', scale=CLS_COLORS, legend=None),
        tooltip=['Label', 'Jumlah']).properties(height=260)


@st.cache_resource(show_spinner='Memuat model teacher IndoBERT…')
def get_teacher(name):
    return Teacher(name)


@st.cache_resource(show_spinner='Memuat IndoBERT untuk embedding…')
def get_embedder(name):
    return Embedder(name)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title('🧭 ADEL-Sent Studio')
    st.caption('Adaptive Error-Driven Learning for Robust Indonesian Sentiment Analysis')
    labels = [('✅ ' if done(i) else ('🔹 ' if ready(i) else '🔒 ')) + s for i, s in enumerate(STEPS)]
    S.setdefault('nav', STEPS[S.step])
    choice = st.radio('Langkah', STEPS, key='nav', format_func=lambda s: labels[STEPS.index(s)])
    S.step = STEPS.index(choice)
    st.divider()
    with st.expander('⚙️ Pengaturan model', expanded=False):
        S.setdefault('teacher_name', DEFAULT_TEACHER)
        S.setdefault('base_name', DEFAULT_BASE)
        st.text_input('Teacher (pelabel) — ID HuggingFace / path lokal', key='teacher_name')
        st.text_input('IndoBERT dasar (embedding & fine-tune)', key='base_name')
        st.caption('Model diambil dari cache HuggingFace bila sudah ada (offline).')
    if st.button('↺ Mulai ulang semua', use_container_width=True):
        for k in list(S.keys()):
            if k not in ('teacher_name', 'base_name'):
                del S[k]
        st.rerun()

def finish(msg=None):
    """Simpan pesan lalu muat ulang agar status langkah di sidebar ikut diperbarui."""
    if msg: S.flash = msg
    st.rerun()


step = S.step
st.header(STEPS[step])
if 'flash' in S:
    st.success(S.pop('flash'))
if not ready(step):
    st.warning('Selesaikan langkah sebelumnya terlebih dahulu.')
    st.stop()

# ================================================================== 1. UPLOAD
if step == 0:
    st.markdown('<p class="step-cap">Unggah CSV/Excel berisi ulasan. Format ekspor Google Play Console dikenali otomatis, '
                'termasuk baris rusak yang seluruhnya dibungkus tanda kutip.</p>', unsafe_allow_html=True)
    c1, c2 = st.columns([3, 1])
    up = c1.file_uploader('Dataset ulasan', type=['csv', 'txt', 'tsv', 'xlsx', 'xls'])
    use_demo = c2.button('Pakai dataset contoh', help='Ulasan Play Store aplikasi pesantren (1.029 baris)')
    if up is not None and S.get('file_name') != up.name:
        df, notes = read_any(up.name, up.getvalue())
        reset_from(1); S.raw_df, S.notes, S.file_name = df, notes, up.name
        S.text_col, S.star_col = guess_columns(df)
    if use_demo:
        with open(Path(__file__).parent / 'contoh_data' / 'ulasan_playstore_contoh.csv', 'rb') as f:
            df, notes = read_any('contoh.csv', f.read())
        reset_from(1); S.raw_df, S.notes, S.file_name = df, notes, 'ulasan_playstore_contoh.csv'
        S.text_col, S.star_col = guess_columns(df)
    if 'raw_df' in S:
        df = S.raw_df
        for n in S.notes: st.info('🔧 ' + n)
        m1, m2, m3 = st.columns(3)
        m1.metric('Baris', f'{len(df):,}'.replace(',', '.'))
        m2.metric('Kolom', len(df.columns))
        m3.metric('Berkas', S.file_name)
        cols = list(df.columns)
        a, b = st.columns(2)
        tc = a.selectbox('Kolom teks ulasan', cols, index=cols.index(S.text_col) if S.text_col in cols else 0)
        opts = ['(tidak ada)'] + cols
        sc = b.selectbox('Kolom rating bintang (opsional, dipakai sebagai sinyal kedua)', opts,
                         index=opts.index(S.star_col) if S.star_col in cols else 0)
        if tc != S.text_col or (sc if sc != '(tidak ada)' else None) != S.star_col:
            reset_from(1)
        S.text_col, S.star_col = tc, (None if sc == '(tidak ada)' else sc)
        n_text = (df[tc].astype(str).str.strip().replace('nan', '') != '').sum()
        st.caption(f'{n_text} baris memiliki teks pada kolom **{tc}**.')
        st.dataframe(df[[c for c in [tc, S.star_col] if c] + [c for c in cols if c not in (tc, S.star_col)][:4]].head(50),
                     use_container_width=True, height=300)
    next_button(0)

# ================================================================== 2. PREPROCESSING
elif step == 1:
    df = S.raw_df
    st.markdown('<p class="step-cap">Pembersihan teks dan normalisasi bahasa informal (slang, singkatan, huruf berulang, emoji). '
                'Teks asli tetap disimpan untuk IndoBERT; teks ternormalisasi dipakai student TF-IDF.</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    drop_dup = c1.checkbox('Hapus teks duplikat', value=False,
                           help='Ulasan pendek seperti "Mantap" wajar muncul berulang; biarkan bila ingin distribusi asli.')
    min_words = c2.number_input('Minimal jumlah kata', 1, 20, 1)
    max_rows = c3.number_input('Batasi jumlah baris (0 = semua)', 0, 100000, 0,
                               help='Berguna untuk uji cepat pada dataset besar.')
    with st.expander(f'📖 Kamus normalisasi slang ({len(SLANG)} entri) — bisa diedit'):
        sl = pd.DataFrame(sorted(S.get('slang', SLANG).items()), columns=['slang', 'baku'])
        sl = st.data_editor(sl, num_rows='dynamic', use_container_width=True, height=260, key='slang_editor')
        slang = {str(a).strip().lower(): str(b).strip().lower() for a, b in sl.values if str(a).strip()}
    if st.button('Jalankan preprocessing', type='primary'):
        d = pd.DataFrame({'text': df[S.text_col].astype(str).str.strip()})
        d['star'] = pd.to_numeric(df[S.star_col], errors='coerce') if S.star_col else np.nan
        d = d[(d.text != '') & (d.text.str.lower() != 'nan')]
        n0 = len(d)
        if drop_dup: d = d.drop_duplicates('text')
        d['text_bert'] = d.text.map(light)
        d['text_norm'] = d.text.map(lambda t: normalize(t, slang))
        d = d[d.text_norm.str.split().str.len() >= min_words]
        if max_rows: d = d.head(int(max_rows))
        d = d.reset_index(drop=True)
        reset_from(2); S.data, S.slang = d, slang
        S.prep_info = dict(awal=len(df), berteks=n0, akhir=len(d))
        finish(f'Preprocessing selesai: {len(d)} ulasan siap diproses.')
    if 'data' in S:
        d, info = S.data, S.prep_info
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Baris awal', info['awal']); m2.metric('Berisi teks', info['berteks'])
        m3.metric('Siap diproses', info['akhir']); m4.metric('Rata-rata kata', f"{d.text.str.split().str.len().mean():.1f}")
        a, b = st.columns([3, 2])
        a.dataframe(d[['text', 'text_norm', 'star']].rename(columns={'text': 'Teks asli', 'text_norm': 'Teks ternormalisasi', 'star': 'Bintang'}),
                    use_container_width=True, height=320)
        wc = pd.DataFrame({'Jumlah kata': d.text.str.split().str.len().clip(upper=60)})
        b.altair_chart(alt.Chart(wc, title='Panjang ulasan (kata, dipotong di 60)').mark_bar(color='#2a78d6').encode(
            x=alt.X('Jumlah kata:Q', bin=alt.Bin(maxbins=30)), y=alt.Y('count()', title='Ulasan'),
            tooltip=[alt.Tooltip('count()', title='Ulasan')]).properties(height=300), use_container_width=True)
    next_button(1)

# ================================================================== 3. TEACHER LABELING
elif step == 2:
    d = S.data
    st.markdown(f'<p class="step-cap">Label otomatis (silver) diambil dari model IndoBERT hasil penelitian sebelumnya: '
                f'<code>{S.teacher_name}</code>. Setiap ulasan mendapat probabilitas positif/netral/negatif dan tingkat keyakinan.</p>',
                unsafe_allow_html=True)
    if st.button('Jalankan pelabelan otomatis', type='primary'):
        t0 = time.time()
        teacher = get_teacher(S.teacher_name)
        bar = st.progress(0.0, text='Memberi label…')
        Q = teacher.predict_proba(d.text_bert.tolist(), progress=lambda p: bar.progress(p, text=f'Memberi label… {p:.0%}'))
        bar.empty()
        reset_from(3); S.Q = Q
        d['label_indobert'] = [CLASSES[i] for i in Q.argmax(1)]
        d['conf_indobert'] = Q.max(1)
        d[['p_pos', 'p_neu', 'p_neg']] = Q
        S.data = d
        finish(f'{len(d)} ulasan dilabel dalam {time.time() - t0:.0f} detik.')
    if 'Q' in S:
        d = S.data
        a, b = st.columns(2)
        a.altair_chart(dist_chart(d.label_indobert, 'Distribusi label IndoBERT'), use_container_width=True)
        cf = d.assign(Label=d.label_indobert.map(LABEL_ID))
        b.altair_chart(alt.Chart(cf, title='Keyakinan teacher per label').mark_bar(opacity=.9).encode(
            x=alt.X('conf_indobert:Q', bin=alt.Bin(step=.05), title='Keyakinan (probabilitas maks.)'),
            y=alt.Y('count()', stack=True, title='Ulasan'),
            color=alt.Color('Label:N', scale=CLS_COLORS, legend=alt.Legend(orient='top', title=None)),
            tooltip=['Label', alt.Tooltip('count()', title='Ulasan')]).properties(height=260), use_container_width=True)
        low = (d.conf_indobert < .9).mean()
        st.caption(f'{low:.0%} ulasan berkeyakinan < 0,90 — kandidat utama pemeriksaan ADEL-Sent.')
        if d.star.notna().any():
            from sklearn.metrics import cohen_kappa_score
            ls = d.star.map(lambda s: np.nan if pd.isna(s) else ('positive' if s >= 4 else 'neutral' if s == 3 else 'negative'))
            ok = ls.notna()
            kappa = cohen_kappa_score(d.label_indobert[ok], ls[ok])
            agree = (d.label_indobert[ok] == ls[ok]).mean()
            st.subheader('Konsistensi dengan rating bintang')
            c1, c2 = st.columns([1, 2])
            c1.metric('Kesepakatan dengan bintang', f'{agree:.1%}')
            c1.metric('Cohen κ', f'{kappa:.3f}')
            ct = pd.crosstab(d.star[ok].astype(int), d.label_indobert[ok].map(LABEL_ID))
            c2.dataframe(ct[[c for c in ['Positif', 'Netral', 'Negatif'] if c in ct]], use_container_width=True)
            st.caption('Bintang dipakai ADEL-Sent sebagai sinyal kedua yang lemah. Ulasan bintang 5 berisi keluhan dan '
                       'bintang 1 berisi pujian sama-sama umum.')
        with st.expander('Lihat data berlabel'):
            st.dataframe(d[['text', 'star', 'label_indobert', 'conf_indobert']], use_container_width=True, height=300)
        st.download_button('⬇️ Unduh label IndoBERT (CSV)', d.to_csv(index=False).encode('utf-8'),
                           'label_indobert.csv', 'text/csv')
    next_button(2)

# ================================================================== 4. REFERENCE LABELS
elif step == 3:
    d = S.data
    st.markdown('<p class="step-cap">Label referensi (gold) hanya dipakai untuk <b>mengukur</b> kualitas, tidak untuk melatih. '
                'Tanpa label referensi, evaluasi memakai protokol <i>silver-recovery</i>: noise disuntikkan ke label IndoBERT, '
                'lalu diukur seberapa baik model memulihkannya.</p>', unsafe_allow_html=True)
    mode = st.radio('Sumber label referensi', ['Lewati (pakai silver-recovery)', 'Anotasi sampel di aplikasi',
                                               'Unggah berkas label'], horizontal=True, key='ref_mode')
    ref = S.get('ref', np.full(len(d), -1))
    if mode.startswith('Lewati'):
        if st.button('Gunakan protokol silver-recovery', type='primary'):
            S.ref = np.full(len(d), -1); S.ref_done = True; S.pop('eval', None); finish('Protokol silver-recovery dipilih.')
    elif mode.startswith('Anotasi'):
        n = st.slider('Jumlah sampel untuk dianotasi', 30, min(400, len(d)), min(120, len(d)), step=10)
        rng = np.random.default_rng(0)
        # sampling berstrata dari label teacher, dengan prioritas keyakinan rendah
        idx = (d.assign(r=rng.random(len(d)) * d.conf_indobert).sort_values('r')
               .groupby('label_indobert', group_keys=False).apply(lambda g: g.head(max(10, int(n * len(g) / len(d)))))
               .index[:n])
        ed = pd.DataFrame({'id': idx, 'Teks': d.text[idx].values,
                           'Label': [LABEL_ID[CLASSES[ref[i]]] if ref[i] >= 0 else None for i in idx]})
        st.caption('Isi kolom **Label** (Positif/Netral/Negatif). Label IndoBERT sengaja tidak ditampilkan agar anotasi tidak bias.')
        ed = st.data_editor(ed, column_config={
            'id': st.column_config.NumberColumn(disabled=True, width='small'),
            'Teks': st.column_config.TextColumn(disabled=True, width='large'),
            'Label': st.column_config.SelectboxColumn(options=['Positif', 'Netral', 'Negatif'], required=False)},
            hide_index=True, use_container_width=True, height=420, key='annot')
        filled = ed.Label.notna().sum()
        st.progress(filled / len(ed), text=f'{filled}/{len(ed)} teranotasi')
        if st.button('Simpan anotasi', type='primary', disabled=filled < 15):
            r = np.full(len(d), -1)
            for i, lab in zip(ed.id, ed.Label):
                if lab in ID_LABEL: r[int(i)] = C2I[ID_LABEL[lab]]
            S.ref = r; S.ref_done = True; S.pop('eval', None); finish(f'{int((r >= 0).sum())} label referensi disimpan.')
    else:
        st.caption('Berkas CSV dengan kolom teks yang sama persis dengan dataset dan kolom label '
                   '(positive/neutral/negative atau positif/netral/negatif atau P/U/N).')
        f = st.file_uploader('Berkas label referensi', type=['csv', 'xlsx'])
        if f is not None:
            sheet = 0
            if f.name.lower().endswith(('.xlsx', '.xls')):
                sheets = excel_sheets(f.getvalue())
                sheet = st.selectbox('Lembar', sheets, index=sheets.index('Label_Final') if 'Label_Final' in sheets else 0,
                                     help='Untuk Template Anotasi ADEL-Sent, pilih lembar Label_Final.')
            rd, _ = read_any(f.name, f.getvalue(), sheet_name=sheet)
            rd = rd.dropna(how='all')
            a, b = st.columns(2)
            tcol = a.selectbox('Kolom teks', list(rd.columns))
            lcol = b.selectbox('Kolom label', list(rd.columns), index=len(rd.columns) - 1)
            norm = {'positive': 0, 'positif': 0, 'pos': 0, 'p': 0, 'neutral': 1, 'netral': 1, 'neu': 1, 'u': 1,
                    'negative': 2, 'negatif': 2, 'neg': 2, 'n': 2}
            mp = {str(t).strip(): norm.get(str(l).strip().lower(), -1) for t, l in zip(rd[tcol], rd[lcol])}
            r = np.array([mp.get(t.strip(), -1) for t in d.text])
            st.info(f'{(r >= 0).sum()} dari {len(d)} ulasan cocok dengan label referensi.')
            if st.button('Gunakan label ini', type='primary', disabled=(r >= 0).sum() < 15):
                S.ref = r; S.ref_done = True; S.pop('eval', None); finish(f'{int((r >= 0).sum())} label referensi dipakai.')
    if S.get('ref_done'):
        r = S.ref
        if (r >= 0).sum() == 0:
            st.success('Evaluasi akan memakai protokol silver-recovery.')
        else:
            from sklearn.metrics import accuracy_score, f1_score, classification_report
            m = r >= 0
            yt = S.Q.argmax(1)[m]
            c1, c2, c3 = st.columns(3)
            c1.metric('Ulasan berlabel referensi', int(m.sum()))
            c2.metric('Akurasi teacher', f'{accuracy_score(r[m], yt):.1%}')
            c3.metric('Macro-F1 teacher', f'{f1_score(r[m], yt, average="macro"):.3f}')
            cm = pd.crosstab(pd.Series(r[m]).map(lambda i: LABEL_ID[CLASSES[i]]).rename('Referensi'),
                             pd.Series(yt).map(lambda i: LABEL_ID[CLASSES[i]]).rename('IndoBERT'))
            st.dataframe(cm, use_container_width=False)
    next_button(3)

# ================================================================== 5. ADEL-SENT
elif step == 4:
    d, Q = S.data, S.Q
    has_star = d.star.notna().any()
    st.markdown('<p class="step-cap">ADEL-Sent melatih student secara iteratif. Error out-of-fold dipakai untuk (1) memberi bobot '
                'lebih pada sampel sulit-tapi-bersih, (2) mengoreksi label tersangka noise, dan (3) memperbanyak sampel yang '
                'masih salah dengan augmentasi bahasa informal.</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    student = c1.selectbox('Student', ['TF-IDF + LR (cepat)', 'Embedding IndoBERT + LR', 'Hybrid TF-IDF + Embedding'],
                           index=2, help='Embedding membutuhkan IndoBERT dasar; menghitung embedding memakan waktu ±1 menit per 500 ulasan di CPU.')
    version = c2.selectbox('Versi', ['v2 (disarankan)', 'v1'], help='v2: small-loss gate, bobot dibatasi, augmentasi hanya sampel tepercaya.')
    rounds = c3.slider('Jumlah ronde', 1, 5, 3)
    with st.expander('Hyperparameter lanjutan'):
        a, b, c, e = st.columns(4)
        tau = a.slider('τ keyakinan teacher', .5, .99, .90, .01)
        eta = b.slider('η kekuatan koreksi', 0., 1., .6, .05)
        n_aug = c.slider('Augmentasi per sampel', 0, 4, 2)
        q_gate = e.slider('Small-loss gate (v2)', .05, .4, .15, .05)
        a, b, c, e = st.columns(4)
        use_star = a.checkbox('Pakai prior bintang', value=has_star, disabled=not has_star)
        use_corr = b.checkbox('Koreksi label', value=True)
        use_rw = c.checkbox('Reweighting adaptif', value=True)
        use_cb = e.checkbox('Class-balance', value=True)
    S.adel_cfg = dict(student=student, version=2 if version.startswith('v2') else 1, rounds=rounds,
                      kw=dict(tau_conf=tau, eta=eta, n_aug=n_aug, q_gate=q_gate, use_star=use_star,
                              use_correction=use_corr, use_reweight=use_rw, use_classbal=use_cb, use_aug=n_aug > 0))

    def make_factory(student):
        if student.startswith('TF-IDF'):
            return (lambda: TfidfLR()), None
        emb = get_embedder(S.base_name)
        texts = d.text.tolist()
        bar = st.progress(0.0, text='Menghitung embedding IndoBERT…')
        emb(texts, progress=lambda p: bar.progress(p, text=f'Menghitung embedding IndoBERT… {p:.0%}'))
        if 'aug_pool' not in S or len(S.aug_pool) != len(set(texts)):
            r = random.Random(42)
            S.aug_pool = {t: [perturb(t, r) for _ in range(4)] for t in texts}
        emb([a for v in S.aug_pool.values() for a in v],
            progress=lambda p: bar.progress(p, text=f'Embedding varian augmentasi… {p:.0%}'))
        bar.empty()
        return ((lambda: EmbLR(emb)) if student.startswith('Embedding') else (lambda: HybridLR(emb))), S.aug_pool

    S.make_factory = make_factory
    if st.button('Jalankan ADEL-Sent', type='primary'):
        cfg = S.adel_cfg
        make, pool = make_factory(cfg['student'])
        log = st.empty(); bar = st.progress(0.0, text='Ronde 1…')
        hist = []

        def cb(r, R, h):
            hist.append(h); bar.progress((r + 1) / (R + 1), text=f'Ronde {r + 1}/{R} selesai')
            log.dataframe(pd.DataFrame(hist), use_container_width=True)
        t0 = time.time()
        m = ADELSent(make, rounds=cfg['rounds'], version=cfg['version'], seed=0, aug_pool=pool, callback=cb, **cfg['kw'])
        m.fit(d.text.tolist(), Q, d.star.values if has_star else None)
        bar.progress(1.0, text='Model final terlatih'); log.empty(); bar.empty()
        reset_from(5)
        S.adel = dict(model=m, Y=m.Y_final, w=m.w_final, suspect=m.suspect, history=m.history,
                      cfg=cfg, secs=time.time() - t0)
        d['label_adel'] = [CLASSES[i] for i in m.Y_final.argmax(1)]
        d['adel_conf'] = m.Y_final.max(1); d['adel_bobot'] = m.w_final; d['adel_tersangka_noise'] = m.suspect
        S.data = d
        finish()
    if 'adel' in S:
        A = S.adel; d = S.data
        chg = d.label_adel != d.label_indobert
        st.success(f"Selesai dalam {A['secs']:.0f} detik · {chg.sum()} label dikoreksi · {int(A['suspect'].sum())} ulasan ditandai tersangka noise.")
        H = pd.DataFrame(A['history']).rename(columns={'round': 'Ronde', 'oof_err': 'Error OOF', 'n_suspect': 'Tersangka',
                                                      'n_corrected': 'Dikoreksi', 'n_aug_src': 'Sumber augmentasi', 'mean_E': 'Rata-rata error'})
        H['Ronde'] += 1
        a, b = st.columns(2)
        hl = H.melt('Ronde', ['Tersangka', 'Sumber augmentasi'], var_name='Ukuran', value_name='Jumlah')
        a.altair_chart(alt.Chart(hl, title='Dinamika per ronde (ulasan)').mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2).encode(
            x=alt.X('Ronde:O', axis=alt.Axis(labelAngle=0)), y=alt.Y('Jumlah:Q', title='Ulasan'),
            color=alt.Color('Ukuran:N', scale=alt.Scale(domain=['Tersangka', 'Sumber augmentasi'], range=['#eb6834', '#2a78d6']),
                            legend=alt.Legend(orient='top', title=None)),
            tooltip=['Ronde', 'Ukuran', 'Jumlah']).properties(height=280), use_container_width=True)
        both = pd.concat([d.label_indobert.map(LABEL_ID).value_counts().rename('IndoBERT'),
                          d.label_adel.map(LABEL_ID).value_counts().rename('ADEL-Sent')], axis=1).fillna(0)
        both = both.rename_axis('Label').reset_index().melt('Label', var_name='Sumber', value_name='Jumlah')
        b.altair_chart(alt.Chart(both, title='Distribusi label: sebelum vs sesudah').mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X('Label:N', sort=['Positif', 'Netral', 'Negatif'], title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset('Sumber:N', sort=['IndoBERT', 'ADEL-Sent']), y='Jumlah:Q',
            color=alt.Color('Sumber:N', scale=alt.Scale(domain=['IndoBERT', 'ADEL-Sent'], range=['#8c8b86', '#2a78d6']),
                            legend=alt.Legend(orient='top', title=None)),
            tooltip=['Label', 'Sumber', 'Jumlah']).properties(height=280), use_container_width=True)
        a.caption('Tersangka noise dikoreksi secara lunak tiap ronde; sumber augmentasi = ulasan salah-prediksi yang diperbanyak.')
        with st.expander('Riwayat per ronde'):
            st.dataframe(H.round(3), use_container_width=True, hide_index=True)
        st.subheader('Transisi label')
        order = ['Positif', 'Netral', 'Negatif']
        tr = pd.crosstab(d.label_indobert.map(LABEL_ID).rename('IndoBERT ↓ / ADEL-Sent →'), d.label_adel.map(LABEL_ID))
        tr = tr.reindex(index=order, columns=order, fill_value=0)
        st.dataframe(tr, use_container_width=False)
        if S.get('ref') is not None and (S.ref >= 0).any():
            from sklearn.metrics import accuracy_score, f1_score
            m_ = S.ref >= 0
            y_t = S.Q.argmax(1)[m_]; y_a = S.adel['Y'].argmax(1)[m_]
            c1, c2 = st.columns(2)
            c1.metric('Akurasi label vs referensi', f'{accuracy_score(S.ref[m_], y_a):.1%}',
                      f'{(accuracy_score(S.ref[m_], y_a) - accuracy_score(S.ref[m_], y_t)) * 100:+.1f} poin vs IndoBERT')
            c2.metric('Macro-F1 label vs referensi', f'{f1_score(S.ref[m_], y_a, average="macro"):.3f}',
                      f'{f1_score(S.ref[m_], y_a, average="macro") - f1_score(S.ref[m_], y_t, average="macro"):+.3f}')
        st.subheader('Ulasan yang labelnya dikoreksi')
        show = d[chg][['text', 'star', 'label_indobert', 'conf_indobert', 'label_adel', 'adel_conf']].copy()
        show['label_indobert'] = show.label_indobert.map(LABEL_ID); show['label_adel'] = show.label_adel.map(LABEL_ID)
        st.dataframe(show.rename(columns={'text': 'Teks', 'star': 'Bintang', 'label_indobert': 'IndoBERT', 'conf_indobert': 'Keyakinan',
                                          'label_adel': 'ADEL-Sent', 'adel_conf': 'Keyakinan ADEL'}),
                     use_container_width=True, height=320)
        st.caption('Tip: periksa daftar ini secara manual — inilah ulasan yang paling mungkin salah label.')
    next_button(4)

# ================================================================== 6. EVALUATION
elif step == 5:
    d, Q = S.data, S.Q
    ref = S.get('ref', np.full(len(d), -1))
    has_ref = (ref >= 0).sum() >= 15
    st.markdown('<p class="step-cap">Cross-validation: student dilatih hanya dengan label silver IndoBERT (ditambah noise sintetis), '
                f'lalu diuji terhadap <b>{"label referensi" if has_ref else "label silver (silver-recovery)"}</b>. '
                'Uji robustness mencakup noise label pada data latih dan perturbasi teks uji (typo, hapus vokal, huruf kapital, elongasi).</p>',
                unsafe_allow_html=True)
    if not has_ref:
        st.info('Tanpa label referensi, noise 0% hanya mengukur kesepakatan dengan teacher. Perhatikan terutama baris noise > 0%.')
    cfg = S.get('adel_cfg', dict(student='TF-IDF + LR (cepat)', version=2, rounds=3, kw={}))
    c1, c2, c3, c4 = st.columns(4)
    student = c1.selectbox('Student', ['TF-IDF + LR (cepat)', 'Embedding IndoBERT + LR', 'Hybrid TF-IDF + Embedding'],
                           index=['TF-IDF + LR (cepat)', 'Embedding IndoBERT + LR', 'Hybrid TF-IDF + Embedding'].index(cfg['student']))
    noises = c2.multiselect('Noise label latih', [0.0, 0.1, 0.2, 0.3], default=[0.0, 0.2, 0.3], format_func=lambda x: f'{int(x * 100)}%')
    folds = c3.slider('Fold', 3, 10, 5)
    reps = c4.slider('Ulangan', 1, 3, 1)
    pert = st.checkbox('Uji juga pada teks terperturbasi', value=True)
    n_fit = reps * folds * max(1, len(noises)) * 2
    st.caption(f'Akan melatih {n_fit} model (masing-masing ADEL {cfg["rounds"]} ronde). '
               + ('Perkiraan: ±{:.0f} menit di CPU.'.format(n_fit * (0.15 if student.startswith('TF') else 0.25))))
    if st.button('Jalankan evaluasi', type='primary', disabled=not noises):
        make, pool = S.make_factory(student) if 'make_factory' in S else ((lambda: TfidfLR()), None)
        bar = st.progress(0.0, text='Mulai…')
        R, protocol = run_cv(d.text.tolist(), Q, d.star.values if d.star.notna().any() else None, make,
                             ref=ref if has_ref else None, noise_levels=sorted(noises), n_folds=folds, repeats=reps,
                             test_perturb=pert, aug_pool=pool,
                             adel_kwargs=dict(rounds=cfg['rounds'], version=cfg['version'], **cfg['kw']),
                             progress=lambda p, t: bar.progress(p, text=t))
        bar.empty()
        S.eval = dict(R=R, protocol=protocol, student=student, test=paired_test(R))
        finish(f'Evaluasi selesai ({len(R)} hasil per fold).')
    if 'eval' in S:
        E = S.eval; R = E['R']
        st.caption(f"Protokol: **{E['protocol']}** · student: **{E['student']}**")
        T = R.groupby(['noise', 'split', 'model']).f1.agg(['mean', 'std']).reset_index()
        T['Noise'] = (T.noise * 100).astype(int).astype(str) + '%'
        splits = [sp for sp in ['asli', 'terperturbasi'] if sp in set(T.split)]
        cols = st.columns(len(splits))
        tv = float(T[T.model == 'Teacher IndoBERT']['mean'].iloc[0]) if (T.model == 'Teacher IndoBERT').any() else None
        ymin = max(0.0, float((T['mean'] - T['std'].fillna(0)).min()) - .03)
        ymax = min(1.0, float((T['mean'] + T['std'].fillna(0)).max()) + .03)
        for col, sp in zip(cols, splits):
            Ts = T[(T.model != 'Teacher IndoBERT') & (T.split == sp)].assign(lo=lambda x: x['mean'] - x['std'].fillna(0),
                                                                               hi=lambda x: x['mean'] + x['std'].fillna(0))
            base = alt.Chart(Ts)
            yenc = alt.Y('mean:Q', title='Macro-F1', scale=alt.Scale(domain=[ymin, ymax]))
            pres = [m for m in MODEL_COLORS.domain if m in set(Ts.model)]
            cmap = dict(zip(MODEL_COLORS.domain, MODEL_COLORS.range))
            cenc = alt.Color('model:N', scale=alt.Scale(domain=pres, range=[cmap[m] for m in pres]),
                             legend=alt.Legend(orient='top', title=None))
            xenc = alt.X('noise:Q', title='Noise label pada data latih', scale=alt.Scale(nice=False, padding=12),
                         axis=alt.Axis(format='%', values=sorted(T.noise.unique())))
            line = base.mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=80, filled=True)).encode(
                x=xenc, y=yenc, color=cenc,
                tooltip=[alt.Tooltip('model:N', title='Model'), 'Noise', alt.Tooltip('mean:Q', title='Macro-F1', format='.3f'),
                         alt.Tooltip('std:Q', title='Std antar fold', format='.3f')])
            err = base.mark_rule(strokeWidth=1.5, opacity=.45).encode(x=xenc, y=alt.Y('lo:Q', scale=alt.Scale(domain=[ymin, ymax])),
                                                                      y2='hi:Q', color=cenc)
            layers = [err, line]
            if tv is not None and sp == 'asli':
                layers.append(alt.Chart(pd.DataFrame({'y': [tv], 't': [f'Teacher IndoBERT (zero-shot): {tv:.3f}']})).mark_rule(
                    strokeDash=[4, 4], color='#8c8b86', strokeWidth=1.5).encode(y=alt.Y('y:Q', scale=alt.Scale(domain=[ymin, ymax])), tooltip=alt.Tooltip('t:N', title='Garis putus')))
            title = 'Teks uji asli' if sp == 'asli' else 'Teks uji terperturbasi (typo/singkatan)'
            col.altair_chart(alt.layer(*layers).properties(height=300, title=title), use_container_width=True)
        if tv is not None:
            st.caption(f'Garis putus-putus = teacher IndoBERT zero-shot ({tv:.3f}). Garis vertikal tipis = ±1 std antar fold.')
        tbl = R.groupby(['noise', 'split', 'model']).f1.mean().unstack('model').round(3)
        if {'ADEL-Sent', 'Baseline (silver-hard)'} <= set(tbl.columns):
            tbl['Δ ADEL − baseline'] = (tbl['ADEL-Sent'] - tbl['Baseline (silver-hard)']).round(3)
        tbl.index = tbl.index.set_levels([[f'{int(x * 100)}%' for x in tbl.index.levels[0]], tbl.index.levels[1]])
        st.dataframe(tbl, use_container_width=True)
        t = E['test']
        if t:
            c1, c2, c3 = st.columns(3)
            c1.metric('Rata-rata Δ macro-F1', f"{t['mean_delta']:+.3f}")
            c2.metric('ADEL menang', f"{t['wins']}/{t['n']} sel")
            c3.metric('p (corrected t)', f"{t['p']:.4f}")
            st.caption('Uji berpasangan per sel (noise × jenis teks × fold). Sel tidak sepenuhnya independen; nilai p bersifat indikatif.')
        st.download_button('⬇️ Unduh hasil per fold (CSV)', R.to_csv(index=False).encode('utf-8'), 'hasil_evaluasi_per_fold.csv', 'text/csv')
    next_button(5)

# ================================================================== 7. FINAL
elif step == 6:
    d, A = S.data, S.adel
    st.markdown('<p class="step-cap">Model akhir ADEL-Sent siap dipakai. Anda bisa melatih ulang student final dengan IndoBERT '
                'fine-tune (lebih akurat pada teks informal, tetapi lambat di CPU), mencoba prediksi, dan mengunduh semua hasil.</p>',
                unsafe_allow_html=True)
    S.setdefault('final', dict(model=A['model'].model, kind=A['cfg']['student']))
    with st.expander('🔁 Latih ulang student final dengan IndoBERT fine-tune (opsional)'):
        c1, c2 = st.columns(2)
        ep = c1.slider('Epoch', 1, 5, 3); ml = c2.slider('Panjang token maks.', 32, 256, 64, 32)
        st.caption(f'Perkiraan: ±{len(d) * ep / 355 * 1.5:.0f} menit di CPU 2 inti (lebih cepat dengan GPU).')
        if st.button('Latih IndoBERT fine-tune'):
            bar = st.progress(0.0, text='Fine-tuning…')
            m = BertFT(S.base_name, epochs=ep, max_len=ml, progress=lambda p: bar.progress(p, text=f'Fine-tuning… {p:.0%}'))
            Y, w = A['Y'], A['w']
            m.fit(d.text.tolist(), Y, A['model']._cb(Y, w))
            bar.empty(); S.final = dict(model=m, kind='IndoBERT fine-tune'); finish('Model final diganti ke IndoBERT fine-tune.')
    fm = S.final
    st.markdown(f"**Model final aktif:** ADEL-Sent v{A['cfg']['version']} · student {fm['kind']}")

    st.subheader('Coba prediksi')
    txt = st.text_area('Tulis ulasan (satu per baris)', 'Aplikasinya sangat membantu pembayaran\nKok gak bisa login terus, minta update mulu\nGimana cara daftar akunnya?')
    lines = [t.strip() for t in txt.splitlines() if t.strip()]
    if lines:
        P = fm['model'].predict_proba(lines)
        teacher = get_teacher(S.teacher_name); PT = teacher.predict_proba(lines)
        out = pd.DataFrame({'Ulasan': lines, 'ADEL-Sent': [LABEL_ID[CLASSES[i]] for i in P.argmax(1)],
                            'Keyakinan': P.max(1).round(3), 'IndoBERT (teacher)': [LABEL_ID[CLASSES[i]] for i in PT.argmax(1)]})
        st.dataframe(out, use_container_width=True, hide_index=True)

    st.subheader('Prediksi massal')
    bf = st.file_uploader('Unggah CSV/Excel baru untuk dilabel dengan model final', type=['csv', 'xlsx'], key='batch')
    if bf is not None:
        bd, _ = read_any(bf.name, bf.getvalue())
        tc, _ = guess_columns(bd)
        tc = st.selectbox('Kolom teks', list(bd.columns), index=list(bd.columns).index(tc) if tc in bd.columns else 0)
        if st.button('Label berkas ini'):
            tx = bd[tc].astype(str).fillna('').tolist()
            P = fm['model'].predict_proba(tx)
            bd['sentimen_adel'] = [CLASSES[i] for i in P.argmax(1)]; bd['keyakinan'] = P.max(1).round(4)
            st.dataframe(bd[[tc, 'sentimen_adel', 'keyakinan']].head(100), use_container_width=True)
            st.download_button('⬇️ Unduh hasil prediksi', bd.to_csv(index=False).encode('utf-8'), 'prediksi_adel_sent.csv', 'text/csv')

    st.subheader('Unduh hasil akhir')
    out = d.copy()
    if S.get('ref') is not None and (S.ref >= 0).any():
        out['label_referensi'] = [CLASSES[i] if i >= 0 else '' for i in S.ref]
    ev = S.get('eval')
    summary = {
        'dibuat': datetime.now().isoformat(timespec='seconds'), 'berkas': S.get('file_name'),
        'jumlah_ulasan': len(d), 'teacher': S.teacher_name, 'indobert_dasar': S.base_name,
        'distribusi_indobert': d.label_indobert.value_counts().to_dict(),
        'distribusi_adel': d.label_adel.value_counts().to_dict(),
        'label_dikoreksi': int((d.label_adel != d.label_indobert).sum()),
        'konfigurasi_adel': {k: v for k, v in A['cfg'].items() if k != 'kw'} | {'hyperparameter': A['cfg']['kw']},
        'riwayat_ronde': A['history'],
        'student_final': fm['kind'],
    }
    if ev:
        summary['evaluasi'] = dict(protokol=ev['protocol'], student=ev['student'], uji_berpasangan=ev['test'],
                                   macro_f1=ev['R'].groupby(['noise', 'split', 'model']).f1.mean().round(4).reset_index().to_dict('records'))
    md = [f"# Laporan ADEL-Sent\n", f"- Berkas: {summary['berkas']} ({len(d)} ulasan)", f"- Teacher: `{S.teacher_name}`",
          f"- ADEL-Sent v{A['cfg']['version']}, student {A['cfg']['student']}, {A['cfg']['rounds']} ronde",
          f"- Label dikoreksi: {summary['label_dikoreksi']}", '', '## Distribusi label', '',
          pd.DataFrame({'IndoBERT': summary['distribusi_indobert'], 'ADEL-Sent': summary['distribusi_adel']}).fillna(0).astype(int).to_markdown(), '']
    if ev:
        md += [f"## Evaluasi ({ev['protocol']})", '', ev['R'].groupby(['noise', 'split', 'model']).f1.mean().unstack('model').round(3).to_markdown(), '']
        if ev['test']:
            t = ev['test']; md.append(f"Δ macro-F1 rata-rata {t['mean_delta']:+.3f}, menang {t['wins']}/{t['n']}, p (corrected resampled t) = {t['p']:.4f}, CI95 [{t['ci_lo']:+.3f}, {t['ci_hi']:+.3f}]")
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button('⬇️ Dataset berlabel (CSV)', out.to_csv(index=False).encode('utf-8'), 'dataset_berlabel_adel_sent.csv', 'text/csv',
                       use_container_width=True)
    c2.download_button('⬇️ Ringkasan (JSON)', json.dumps(summary, indent=1, default=str).encode('utf-8'), 'ringkasan_adel_sent.json',
                       'application/json', use_container_width=True)
    c3.download_button('⬇️ Laporan (Markdown)', '\n'.join(md).encode('utf-8'), 'laporan_adel_sent.md', 'text/markdown',
                       use_container_width=True)
    if fm['kind'].startswith('TF-IDF'):
        c4.download_button('⬇️ Model (pickle)', pickle.dumps(fm['model']), 'model_adel_tfidf.pkl', use_container_width=True)
    elif fm['kind'] == 'IndoBERT fine-tune':
        if c4.button('Siapkan model IndoBERT (zip)', use_container_width=True):
            import tempfile, os
            with tempfile.TemporaryDirectory() as tmp:
                fm['model'].m.save_pretrained(tmp); fm['model'].tok.save_pretrained(tmp)
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
                    for f in os.listdir(tmp): z.write(os.path.join(tmp, f), f)
            st.download_button('⬇️ Unduh model IndoBERT', buf.getvalue(), 'model_adel_indobert.zip', use_container_width=True)
    else:
        c4.caption('Model embedding dipakai langsung di aplikasi (bergantung pada IndoBERT).')
