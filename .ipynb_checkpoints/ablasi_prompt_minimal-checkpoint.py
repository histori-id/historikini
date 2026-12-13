#!/usr/bin/env python3
"""
Ablasi prompt "minimal-edit": ubah HANYA ejaan Soewandi -> EYD, lewat OpenRouter.

Input  : verifikasi_sejarawan_sampel100.xlsx (lembar "Verifikasi"; kolom id dan teks asli)
         + opsional CSV data v1 untuk mengambil metadata persis seperti run pertama
           (article_title, newspaper_name, publication_date, page), di-join lewat id.
Output : CSV berisi id, teks asli, hasil, dan metadata pemanggilan (model, waktu, token, dll).
         Bisa dilanjutkan (resume): id yang sudah berhasil tidak dipanggil ulang.

Pemakaian:
    export OPENROUTER_API_KEY="..."          # kunci API, JANGAN ditulis di skrip
    python ablasi_prompt_minimal.py \
        --input verifikasi_sejarawan_sampel100.xlsx \
        --source-csv pemeriksaan_kontemporer_merge_-_datav1.csv \
        --output hasil_ablasi_minimal_edit.csv

    # cek prompt tanpa memanggil API:
    python ablasi_prompt_minimal.py --input ... --source-csv ... --dry-run

Butuh: pandas, openpyxl, requests.
"""
import argparse
import datetime as dt
import os
import sys
import time

import pandas as pd
import requests

API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "google/gemini-3.8-flash"

PROMPT_TEMPLATE = """Informasi Artikel:
- Judul Artikel: {article_title}
- Koran: {newspaper_name}
- Tanggal Publikasi: {publication_date}
- Halaman: {page}

Teks:
"{text}"

Tugas:
Lakukan normalisasi teks tersebut, yaitu mengubah ejaan kalimat di atas dari ejaan lama (ejaan Soewandi) ke ejaan bahasa Indonesia yang berlaku sekarang.
Selain mengganti ejaan, juga ganti bentuk huruf, kata dan singkatan ke bentuk modern (ejaan bahasa Indonesia yang disempurnakan) yang sama maknanya. 
Jangan mengganti kata yang tidak sama maknanya, menambah atau menghapus kata sehingga makna berubah, mengubah susunan kalimat, atau mengubah nama orang dan tempat. Tuliskan hanya kalimat hasilnya."""


def load_items(input_xlsx, source_csv=None):
    """Ambil id + teks dari berkas dosen; metadata dari CSV sumber bila diberikan."""
    v = pd.read_excel(input_xlsx, sheet_name="Verifikasi")
    v = v.rename(columns={"Teks asli (ejaan lama)": "original_text"})
    if source_csv:
        src = pd.read_csv(source_csv, encoding="utf-8-sig").drop_duplicates("id")
        meta = src[["id", "article_title", "newspaper_name", "publication_date", "page", "original_text"]]
        items = v[["id"]].merge(meta, on="id", how="left", validate="one_to_one")
        missing = items.original_text.isna().sum()
        if missing:
            sys.exit(f"{missing} id tidak ditemukan di {source_csv}")
        # pastikan teks sama dengan yang dinilai dosen
        same = (items.set_index("id").original_text == v.set_index("id").original_text).all()
        if not same:
            sys.exit("Teks asli di CSV sumber berbeda dengan berkas dosen untuk sebagian id.")
    else:
        # tanpa CSV sumber: nomor halaman tidak tersedia, tanggal diformat ulang
        items = pd.DataFrame({
            "id": v["id"],
            "article_title": v["Judul artikel"],
            "newspaper_name": v["Surat kabar"],
            "publication_date": pd.to_datetime(v["Tanggal terbit"]).dt.strftime("%-m/%-d/%Y"),
            "page": "",
            "original_text": v["original_text"],
        })
        print("PERINGATAN: --source-csv tidak diberikan; 'Halaman' kosong dan metadata "
              "mungkin berbeda format dari run pertama.", file=sys.stderr)
    items["id"] = items["id"].astype(int)
    return items


def build_prompt(row):
    return PROMPT_TEMPLATE.format(
        article_title=row.article_title,
        newspaper_name=row.newspaper_name,
        publication_date=row.publication_date,
        page=row.page,
        text=row.original_text,
    )


def clean_output(text):
    t = (text or "").strip()
    # buang tanda kutip pembungkus bila model mengulang format "..."
    for q in ('"', "“", "”", "'"):
        if len(t) >= 2 and t.startswith(q) and t.endswith(q if q != "“" else "”"):
            t = t[1:-1].strip()
    return t


def call_openrouter(prompt, model, api_key, temperature=None, max_retries=5, timeout=120):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if temperature is not None:
        payload["temperature"] = temperature
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.post(API_URL, headers=headers, json=payload, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}: {r.text[:200]}")
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                raise RuntimeError(str(data["error"])[:300])
            choice = data["choices"][0]
            return {
                "raw_output": choice["message"]["content"],
                "finish_reason": choice.get("finish_reason"),
                "model_returned": data.get("model"),
                "provider": data.get("provider"),
                "response_id": data.get("id"),
                "prompt_tokens": (data.get("usage") or {}).get("prompt_tokens"),
                "completion_tokens": (data.get("usage") or {}).get("completion_tokens"),
                "error": None,
            }
        except Exception as e:  # noqa: BLE001
            if attempt == max_retries:
                return {"raw_output": None, "error": str(e)[:500]}
            wait = min(60, 2 ** attempt)
            print(f"  percobaan {attempt} gagal ({str(e)[:120]}); tunggu {wait} dtk", file=sys.stderr)
            time.sleep(wait)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="verifikasi_sejarawan_sampel100.xlsx")
    ap.add_argument("--source-csv", help="CSV data v1 (disarankan, untuk metadata persis)")
    ap.add_argument("--output", default="hasil_ablasi_minimal_edit.csv")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--temperature", type=float, default=None,
                    help="samakan dengan run pertama; kosongkan untuk default penyedia")
    ap.add_argument("--sleep", type=float, default=0.5, help="jeda antarpanggilan (detik)")
    ap.add_argument("--dry-run", action="store_true", help="tampilkan prompt pertama, tanpa memanggil API")
    args = ap.parse_args()

    items = load_items(args.input, args.source_csv)
    print(f"{len(items)} kalimat dimuat dari {args.input}")

    if args.dry_run:
        print("\n--- contoh prompt (id %d) ---\n%s" % (items.iloc[0].id, build_prompt(items.iloc[0])))
        return

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("Setel variabel lingkungan OPENROUTER_API_KEY terlebih dahulu.")

    done = set()
    if os.path.exists(args.output):
        prev = pd.read_csv(args.output)
        done = set(prev.loc[prev.error.isna() & prev.hasil_minimal_edit.notna(), "id"].astype(int))
        print(f"resume: {len(done)} id sudah selesai, dilewati")

    for i, row in enumerate(items.itertuples(index=False), start=1):
        if row.id in done:
            continue
        prompt = build_prompt(row)
        res = call_openrouter(prompt, args.model, api_key, args.temperature)
        rec = {
            "id": row.id,
            "original_text": row.original_text,
            "hasil_minimal_edit": clean_output(res.get("raw_output")) if res.get("raw_output") else None,
            "raw_output": res.get("raw_output"),
            "model_requested": args.model,
            "model_returned": res.get("model_returned"),
            "provider": res.get("provider"),
            "temperature": args.temperature,
            "finish_reason": res.get("finish_reason"),
            "prompt_tokens": res.get("prompt_tokens"),
            "completion_tokens": res.get("completion_tokens"),
            "response_id": res.get("response_id"),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "error": res.get("error"),
            "prompt": prompt,
        }
        # tulis per baris agar aman bila terputus
        pd.DataFrame([rec]).to_csv(args.output, mode="a", index=False,
                                   header=not os.path.exists(args.output), encoding="utf-8")
        status = "OK" if rec["error"] is None else f"GAGAL: {rec['error'][:80]}"
        print(f"[{i}/{len(items)}] id {row.id}: {status}")
        time.sleep(args.sleep)

    # ringkasan; baris gagal yang kemudian berhasil saat resume disaring ke versi terakhir
    out = pd.read_csv(args.output).sort_values("timestamp_utc").drop_duplicates("id", keep="last")
    out.to_csv(args.output, index=False, encoding="utf-8")
    ok = out.error.isna() & out.hasil_minimal_edit.notna()
    print(f"\nSelesai: {ok.sum()}/{len(items)} berhasil; {(~ok).sum()} gagal "
          f"(jalankan ulang perintah yang sama untuk mencoba lagi).")


if __name__ == "__main__":
    main()
