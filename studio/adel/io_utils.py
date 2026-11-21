"""Pembacaan dataset: CSV umum, Excel, dan ekspor Google Play Console (termasuk baris yang seluruhnya ber-quote)."""
import csv, io
import pandas as pd

PLAY_TEXT, PLAY_STAR = 'Review Text', 'Star Rating'


def _decode(raw: bytes) -> str:
    for enc in ('utf-8-sig', 'utf-16', 'latin-1'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode('utf-8', errors='replace')


def excel_sheets(raw: bytes) -> list[str]:
    return pd.ExcelFile(io.BytesIO(raw)).sheet_names


def read_any(name: str, raw: bytes, sheet_name=0) -> tuple[pd.DataFrame, list[str]]:
    """Kembalikan (dataframe, catatan perbaikan)."""
    notes = []
    if name.lower().endswith(('.xlsx', '.xls')):
        return pd.read_excel(io.BytesIO(raw), sheet_name=sheet_name), notes
    text = _decode(raw)
    sample = text[:5000]
    try:
        delim = csv.Sniffer().sniff(sample, delimiters=',;\t|').delimiter
    except csv.Error:
        delim = ','
    reader = csv.reader(io.StringIO(text, newline=''), delimiter=delim)
    header = next(reader)
    rows, fixed, bad = [], 0, 0
    for rec in reader:
        if not rec:
            continue
        if len(rec) == 1 and len(header) > 1 and delim in rec[0]:
            # baris yang seluruhnya dibungkus tanda kutip (bug umum ekspor Play Console)
            rec = next(csv.reader(io.StringIO(rec[0]), delimiter=delim)); fixed += 1
        if len(rec) != len(header):
            if len(rec) > len(header):
                rec = rec[:len(header) - 1] + [delim.join(rec[len(header) - 1:])]
            else:
                rec = rec + [''] * (len(header) - len(rec))
            bad += 1
        rows.append(rec)
    df = pd.DataFrame(rows, columns=[h.strip() for h in header])
    if fixed: notes.append(f'{fixed} baris ber-quote ganda diparsing ulang.')
    if bad: notes.append(f'{bad} baris dengan jumlah kolom tidak sesuai disesuaikan.')
    return df, notes


def guess_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    cols = list(df.columns)
    text_col = PLAY_TEXT if PLAY_TEXT in cols else None
    star_col = PLAY_STAR if PLAY_STAR in cols else None
    if text_col is None:
        cand = [c for c in cols if any(k in c.lower() for k in ('text', 'review', 'ulasan', 'komentar', 'content', 'tweet', 'teks'))]
        if not cand:
            obj = [c for c in cols if df[c].dtype == object]
            cand = sorted(obj, key=lambda c: -df[c].astype(str).str.len().mean())
        text_col = cand[0] if cand else None
    if star_col is None:
        cand = [c for c in cols if any(k in c.lower() for k in ('star', 'rating', 'score', 'bintang', 'nilai'))]
        star_col = cand[0] if cand else None
    return text_col, star_col
