#!/usr/bin/env python3
"""
Analisis normalisasi ejaan Soewandi -> EYD: versi rule-based vs LLM (Gemini) vs koreksi verifikator.

Pemakaian:
    python analisis_normalisasi.py pemeriksaan_kontemporer_merge_-_datav1.csv [folder_keluaran]

Kolom yang dibutuhkan: original_text, kalimat_kontemporer, pemeriksa_1, perbaikan_1,
pemeriksa_2, perbaikan_2.

Keluaran:
    <folder>/pemeriksaan_kontemporer_datav1_rule_based.csv  (data + kolom rule-based + jarak)
    <folder>/ringkasan_angka.json                            (semua angka yang dilaporkan)
Hanya butuh pandas; scipy opsional (untuk uji Mann-Whitney).
"""
import json
import re
import sys
import difflib
from collections import Counter
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# 1. Aturan Soewandi -> EYD
#    dj->j, tj->c, j->y, nj->ny, sj->sy, ch->kh, y->i, kata2/kata² -> kata-kata
#    Urutan penting: y->i dijalankan lebih dulu agar y hasil j->y tidak ikut jadi i;
#    nj->ny dan sj->sy otomatis tercakup oleh j->y.
# ---------------------------------------------------------------------------

def _case_like(src, rep):
    if src.isupper() and len(src) > 1:
        return rep.upper()
    if src[0].isupper():
        return rep[0].upper() + rep[1:]
    return rep


def _sub_ci(pat, rep, text):
    return re.sub(pat, lambda m: _case_like(m.group(0), rep), text, flags=re.I)


_REDUP = re.compile(r"\b([A-Za-z]+?)[2²]([A-Za-z]*)\b")


def _redup(t):
    # kata2 / kata² (+ akhiran opsional, mis. sedalam2nja) -> kata-kata(+akhiran)
    def rep(m):
        base, suf = m.group(1), m.group(2)
        second = base.lower() if base[0].isupper() and not base.isupper() else base
        return f"{base}-{second}{suf}"
    return _REDUP.sub(rep, t)


def _word_rule(w, guarded):
    if not re.search(r"[A-Za-z]", w):
        return w
    is_cap = w[0].isupper()
    if not (guarded and is_cap):          # y -> i
        w = _sub_ci("y", "i", w)
    # dj -> j lewat placeholder supaya tidak terkena j -> y
    w = w.replace("DJ", "\x01").replace("Dj", "\x02").replace("dj", "\x03").replace("dJ", "\x03")
    w = _sub_ci("tj", "c", w)             # tj -> c
    w = _sub_ci("j", "y", w)              # j -> y  (nj->ny, sj->sy ikut)
    w = w.replace("\x01", "J").replace("\x02", "J").replace("\x03", "j")
    if not (guarded and is_cap):          # ch -> kh
        w = _sub_ci("ch", "kh", w)
    return w


def normalize(text, guarded=False):
    """guarded=True: y->i dan ch->kh tidak dikenakan pada kata berhuruf kapital (nama diri)."""
    t = _redup(str(text))
    return re.sub(r"[A-Za-z\x01-\x03]+", lambda m: _word_rule(m.group(0), guarded), t)


# ---------------------------------------------------------------------------
# 2. Metrik
# ---------------------------------------------------------------------------

def tokens(t):
    return re.findall(r"\w+(?:-\w+)*|[^\w\s]", str(t).lower())


def changed_share(ref, hyp):
    """Proporsi token ref yang tidak ada di blok cocok terpanjang dengan hyp (difflib)."""
    a, b = tokens(ref), tokens(hyp)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    same = sum(bl.size for bl in sm.get_matching_blocks())
    return 1 - same / max(len(a), 1)


def cohen_kappa(y1, y2):
    y1, y2 = list(y1), list(y2)
    n = len(y1)
    labels = sorted(set(y1) | set(y2))
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum(c1[l] * c2[l] for l in labels) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po


def main(path, outdir="."):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(path)
    R = {"n_baris": int(len(df))}

    # --- label verifikator & kesepakatan ---
    for c in ["pemeriksa_1", "pemeriksa_2"]:
        R[f"distribusi_{c}"] = df[c].value_counts(normalize=True).round(4).to_dict()
    both = df.dropna(subset=["pemeriksa_1", "pemeriksa_2"])
    R["n_dinilai_keduanya"] = int(len(both))
    k4, po4 = cohen_kappa(both.pemeriksa_1, both.pemeriksa_2)
    R["kappa_semua_kelas"], R["kecocokan_semua_kelas"] = round(k4, 4), round(po4, 4)
    b1 = both.pemeriksa_1.eq("Sesuai")
    b2 = both.pemeriksa_2.eq("Sesuai")
    kb, pob = cohen_kappa(b1, b2)
    R["kappa_biner_sesuai_vs_lainnya"], R["kecocokan_biner_sesuai_vs_lainnya"] = round(kb, 4), round(pob, 4)
    same = ["Sesuai", "Sesuai dengan catatan"]
    m1, m2 = both.pemeriksa_1.isin(same), both.pemeriksa_2.isin(same)
    km, pom = cohen_kappa(m1, m2)
    R["kappa_makna_sama_vs_tidak"], R["kecocokan_makna_sama_vs_tidak"] = round(km, 4), round(pom, 4)
    R["tabel_silang"] = pd.crosstab(both.pemeriksa_1, both.pemeriksa_2).to_dict()

    # --- versi rule-based ---
    df["kalimat_rule_based_ketat"] = df.original_text.map(normalize)
    df["kalimat_rule_based_terlindung"] = df.original_text.map(lambda t: normalize(t, True))
    rb = df.kalimat_rule_based_terlindung
    R["prop_kalimat_diubah_aturan"] = round((df.kalimat_rule_based_ketat != df.original_text).mean(), 4)
    R["n_baris_ketat_beda_terlindung"] = int((df.kalimat_rule_based_ketat != rb).sum())
    R["n_reduplikasi_berakhiran"] = int(df.original_text.str.contains(r"[A-Za-z][2²][A-Za-z]").sum())
    R["n_kalimat_superskrip_2"] = int(df.original_text.str.contains("²").sum())

    # --- versi final manusia: perbaikan_2, lalu perbaikan_1, lalu LLM ---
    human_final = df.perbaikan_2.fillna(df.perbaikan_1).fillna(df.kalimat_kontemporer)
    has_fix = df.perbaikan_2.notna() | df.perbaikan_1.notna()

    R["prop_identik_LLM_vs_rule"] = round((df.kalimat_kontemporer.str.strip() == rb.str.strip()).mean(), 4)
    R["prop_identik_final_manusia_vs_rule"] = round((human_final.str.strip() == rb.str.strip()).mean(), 4)

    df["jarak_LLM_vs_rule"] = [changed_share(a, b) for a, b in zip(rb, df.kalimat_kontemporer)]
    df["jarak_final_manusia_vs_rule"] = [changed_share(a, b) for a, b in zip(rb, human_final)]
    R["jarak_LLM_vs_rule_mean"] = round(df.jarak_LLM_vs_rule.mean(), 4)
    R["jarak_LLM_vs_rule_median"] = round(df.jarak_LLM_vs_rule.median(), 4)
    R["n_kalimat_dikoreksi"] = int(has_fix.sum())
    R["jarak_LLM_vs_rule_mean_dikoreksi"] = round(df.loc[has_fix, "jarak_LLM_vs_rule"].mean(), 4)
    R["jarak_final_manusia_vs_rule_mean_dikoreksi"] = round(df.loc[has_fix, "jarak_final_manusia_vs_rule"].mean(), 4)
    R["prop_koreksi_lebih_dekat_ke_rule"] = round(
        (df.loc[has_fix, "jarak_final_manusia_vs_rule"] < df.loc[has_fix, "jarak_LLM_vs_rule"]).mean(), 4)

    # jarak LLM per label Pemeriksa 2
    R["jarak_LLM_per_label_p2"] = df.groupby("pemeriksa_2").jarak_LLM_vs_rule.agg(["count", "mean", "median"]).round(4).to_dict("index")
    try:
        from scipy.stats import mannwhitneyu
        a = df.loc[df.pemeriksa_2 == "Sesuai", "jarak_LLM_vs_rule"]
        b = df.loc[df.pemeriksa_2 == "Sesuai dengan catatan", "jarak_LLM_vs_rule"]
        u = mannwhitneyu(a, b, alternative="two-sided")
        R["mannwhitney_p2_sesuai_vs_catatan"] = {"U": float(u.statistic), "p": float(u.pvalue), "n1": int(len(a)), "n2": int(len(b))}
    except ImportError:
        R["mannwhitney_p2_sesuai_vs_catatan"] = "scipy tidak terpasang"

    # kata di versi aturan yang tidak muncul di versi LLM (pola intervensi)
    words = lambda t: re.findall(r"\w+(?:-\w+)*", str(t).lower())
    diff = Counter()
    for a, b in zip(rb, df.kalimat_kontemporer):
        sb = set(words(b))
        diff.update(w for w in words(a) if w not in sb)
    R["top30_kata_rule_dihilangkan_LLM"] = diff.most_common(30)

    df.to_csv(out / "pemeriksaan_kontemporer_datav1_rule_based.csv", index=False, encoding="utf-8-sig")
    with open(out / "ringkasan_angka.json", "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2, default=str)
    return R


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    res = main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ".")
    for k, v in res.items():
        if not isinstance(v, (dict, list)):
            print(f"{k:50s} {v}")
