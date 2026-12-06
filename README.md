# Fine-Tuning Small Language Model pada Sistem RAG untuk Layanan Informasi Akademik

**Pengaruh Fine-Tuning Domain-Spesifik pada Small Language Model terhadap Factuality, Faithfulness, dan Hallucination dalam Sistem Retrieval-Augmented Generation**
*(Studi Kasus: Layanan Informasi Akademik Fakultas Ilmu Komputer Universitas Brawijaya)*

Mini project mata kuliah **Metodologi Penelitian dan Penulisan Ilmiah**, Program Studi Teknik Informatika, FILKOM Universitas Brawijaya, 2026.

| | |
|---|---|
| **Penulis** | Rusdiansyah Alief Prasetya (245150207111073) |
| **Isi** | Proposal penelitian Bab 1–3 + uji coba awal (pilot) di Google Colab |
| **Model uji (SLM)** | `Qwen/Qwen2.5-1.5B-Instruct` |
| **Pembangkit dataset & LLM evaluator** | `Qwen/Qwen2.5-7B-Instruct` |
| **Retriever** | `intfloat/multilingual-e5-base` + FAISS (top-k = 4) |
| **Fine-tuning** | QLoRA 4-bit (r = 16, α = 32), 3 epoch |
| **Laporan** | [`laporan/Laporan_MiniProject.pdf`](laporan/Laporan_MiniProject.pdf) |
| **Google Drive** | [Folder hasil pilot](https://drive.google.com/drive/folders/1E2oA8zgtJw4G48hXE6ICSaIO2ojh8V8d) · [Arsip hasil (.zip)](https://drive.google.com/file/d/1_LNIpzY6VEq8amQHba6NEkK2c32jRQyK/view) |
| **Google Colab** | [Buka notebook di Colab](https://colab.research.google.com/drive/1KQQYBbKLaZPgaZdetHpGlwDQ6J0liYkG) |

---

## Daftar Isi
1. [Latar Belakang Singkat](#latar-belakang-singkat)
2. [Rancangan Eksperimen](#rancangan-eksperimen)
3. [Hipotesis](#hipotesis)
4. [Alur Pilot](#alur-pilot)
5. [Hasil Uji Coba Awal](#hasil-uji-coba-awal)
6. [Struktur Repositori](#struktur-repositori)
7. [Cara Menjalankan di Google Colab](#cara-menjalankan-di-google-colab)
8. [Lisensi](#lisensi)

---

## Latar Belakang Singkat

Sistem *Retrieval-Augmented Generation* (RAG) membantu model bahasa menjawab berdasarkan dokumen, tetapi *Small Language Model* (SLM) yang murah dijalankan masih sering mengabaikan konteks atau berhalusinasi. Penelitian ini menguji apakah **fine-tuning berbasis konteks** gaya **RAFT** (*Retrieval-Augmented Fine-Tuning*) membuat SLM lebih faktual dan lebih setia pada dokumen dibandingkan SLM tanpa fine-tuning maupun SLM yang di-fine-tune dengan pasangan tanya-jawab biasa.

## Rancangan Eksperimen

Eksperimen kuantitatif berpasangan (*within-subject*): setiap pertanyaan uji dijawab oleh ketiga kondisi dengan korpus, retriever, prompt, dan *greedy decoding* yang identik.

| Kondisi | Keterangan |
|---|---|
| **K0** (kontrol) | Qwen2.5-1.5B-Instruct + RAG, tanpa fine-tuning |
| **P1** | Fine-tuning QA standar (pertanyaan → jawaban, tanpa konteks) + RAG |
| **P2** | Fine-tuning RAFT: 80% contoh berisi dokumen *oracle* + 3 *distractor* dengan target kutipan + jawaban; 20% hanya *distractor* dengan target menolak menjawab |

**Variabel terikat**

| Variabel | Ukuran |
|---|---|
| Y1 Factuality | Skor 0–2 oleh LLM evaluator terhadap jawaban rujukan |
| Y2 Faithfulness | Proporsi klaim atomik yang didukung konteks hasil retrieval |
| Y3 Hallucination | Biner: ada klaim yang tidak didukung / menjawab pertanyaan yang tak terjawab |
| Y4 Relevansi | Kemiripan kosinus pertanyaan asli dengan pertanyaan yang dibangkitkan dari jawaban |

**Analisis statistik:** uji Friedman / Cochran's Q (omnibus), lalu Wilcoxon *signed-rank* dan McNemar *exact* untuk perbandingan berpasangan, koreksi Holm, interval kepercayaan 95% *bootstrap*.

![Kerangka konsep penelitian](gambar/kerangka.png)

## Hipotesis

- **H1**: Factuality P2 lebih tinggi secara signifikan dibandingkan K0.
- **H2**: Faithfulness P2 lebih tinggi secara signifikan dibandingkan K0.
- **H3**: Tingkat hallucination P2 lebih rendah secara signifikan dibandingkan K0.
- **H4**: Relevansi jawaban P2 lebih tinggi secara signifikan dibandingkan K0.
- **H5**: Faithfulness P2 lebih tinggi secara signifikan dibandingkan P1.

## Alur Pilot

![Diagram alir tahapan penelitian](gambar/flowchart.png)

1. **Korpus**: Peraturan Rektor UB No. 82 Tahun 2024 tentang Penyelenggaraan Pendidikan (144 halaman, 34.954 kata) dipotong menjadi 184 *chunk* (220 kata, tumpang tindih 40 kata).
2. **Dataset**: Qwen2.5-7B-Instruct membangkitkan 540 pasangan QA, 469 lolos penyaringan otomatis. Data dibagi per *chunk* (chunk uji tidak pernah dipakai saat latih): **330 data latih** dan **70 data uji** (28 faktual, 15 prosedural, 17 numerik, 10 tidak terjawab).
3. **Retriever**: multilingual-e5-base + FAISS, hit@4 = **0,85**.
4. **Fine-tuning** dua adapter QLoRA (P1 dan P2) pada GPU T4.
5. **Inferensi** K0 / P1 / P2 pada 70 butir uji.
6. **Penilaian** dengan LLM evaluator dan **uji hipotesis**.

## Hasil Uji Coba Awal

Dijalankan pada Google Colab, GPU **Tesla T4 16 GB**.

**Pelatihan**

| Adapter | Waktu | VRAM puncak | Langkah | Loss awal → akhir |
|---|---|---|---|---|
| P1 (QA standar) | 5,5 menit | 10,0 GB | 63 | 1,95 → 1,04 |
| P2 (RAFT) | 34,6 menit | 14,3 GB | 63 | 1,53 → 0,20 |

**Statistik deskriptif** (rata-rata [IK 95% bootstrap], n = 70)

| Kondisi | Y1 Factuality (0–2) | Y2 Faithfulness | Y3 Hallucination | Y4 Relevansi | Menolak pada soal tak terjawab | Latensi |
|---|---|---|---|---|---|---|
| K0 | 1,157 [0,943; 1,357] | 0,670 [0,571; 0,761] | 0,500 [0,386; 0,614] | 0,898 [0,862; 0,921] | 70% | 3,01 s |
| P1 | 0,871 [0,657; 1,100] | 0,542 [0,430; 0,651] | 0,600 [0,486; 0,714] | 0,926 [0,916; 0,936] | 0% | 2,47 s |
| P2 | 1,143 [0,914; 1,371] | 0,588 [0,479; 0,700] | 0,557 [0,443; 0,671] | 0,814 [0,724; 0,891] | 70% | 1,58 s |

![Grafik hasil pilot](hasil_pilot/grafik_pilot.png)

**Uji hipotesis** (α = 0,05, koreksi Holm)

| Hipotesis | Perbandingan | Uji | p | p Holm | Kesimpulan |
|---|---|---|---|---|---|
| H1 Factuality | P2 vs K0 | Wilcoxon | 0,864 | 1,000 | H0 diterima |
| H2 Faithfulness | P2 vs K0 | Wilcoxon | 0,240 | 0,960 | H0 diterima |
| H3 Hallucination | P2 vs K0 | McNemar exact | 0,585 | 1,000 | H0 diterima |
| H4 Relevansi | P2 vs K0 | Wilcoxon | 0,099 | 0,496 | H0 diterima |
| H5 Faithfulness | P2 vs P1 | Wilcoxon | 0,508 | 1,000 | H0 diterima |

**Ringkasan temuan**

- Pada skala pilot, P2 (RAFT) **belum** meningkatkan factuality, faithfulness, atau menurunkan hallucination secara signifikan dibandingkan K0.
- Fine-tuning QA standar (P1) **menghilangkan kemampuan menolak** pertanyaan tak terjawab (70% → 0%) dan cenderung menurunkan factuality (p = 0,050, eksploratif).
- P2 mempertahankan kemampuan menolak (70%), menghasilkan jawaban paling ringkas, dan latensi terendah (1,58 s), tetapi juga menolak 6 pertanyaan yang sebenarnya dapat dijawab.
- Perbaikan untuk penelitian utama: data uji dinaikkan menjadi 150 butir dengan pemeriksaan manual, penyesuaian epoch/proporsi data tanpa *oracle* karena indikasi *overfitting* P2 (loss 0,20), LLM evaluator dari keluarga model berbeda, dan pelaporan kinerja retriever secara terpisah.

Seluruh keluaran run (dataset QA, adapter, jawaban, skor) juga tersedia di [folder Google Drive](https://drive.google.com/drive/folders/1E2oA8zgtJw4G48hXE6ICSaIO2ojh8V8d) dan [arsip .zip](https://drive.google.com/file/d/1_LNIpzY6VEq8amQHba6NEkK2c32jRQyK/view).

Data lengkap (70 butir uji, 210 jawaban beserta skornya, contoh data latih, dan ringkasan statistik) ada di [`hasil_pilot/hasil_pilot_lengkap.json`](hasil_pilot/hasil_pilot_lengkap.json).

## Struktur Repositori

```
.
├── laporan/
│   ├── Laporan_MiniProject.pdf       # laporan akhir (Bab 1–3 + lampiran hasil pilot)
│   └── Laporan_MiniProject.docx      # versi Word
├── notebook/
│   ├── Pilot_FineTuning_SLM_RAG.ipynb    # notebook pilot versi final (v3)
│   └── arsip/                            # versi sebelumnya (v1, v2)
├── hasil_pilot/
│   ├── Pilot_hasil_run.ipynb         # notebook lengkap dengan output eksekusi di Colab
│   ├── hasil_pilot_lengkap.json      # data uji, jawaban, skor, ringkasan statistik
│   ├── grafik_pilot.png              # grafik Y1–Y4 per kondisi
│   ├── loss_pilot.png                # kurva loss P1 dan P2
│   └── screenshot/                   # tangkapan layar eksekusi (Lampiran D)
├── gambar/
│   ├── flowchart.png                 # diagram alir tahapan penelitian
│   └── kerangka.png                  # kerangka konsep penelitian
├── LICENSE
└── README.md
```

## Cara Menjalankan di Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1KQQYBbKLaZPgaZdetHpGlwDQ6J0liYkG)

Cara tercepat: klik tombol di atas, lalu **File → Save a copy in Drive** agar punya salinan sendiri. Atau ikuti langkah manual berikut.

1. Buka [Google Colab](https://colab.research.google.com/) → **File → Upload notebook**, lalu pilih `notebook/Pilot_FineTuning_SLM_RAG.ipynb`
   (atau buka langsung dari GitHub: **File → Open notebook → GitHub**, tempel URL repositori ini).
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**. Saat Sel 2 meminta izin Google Drive, klik izinkan.
4. Biarkan tab tetap terbuka. Seluruh proses membutuhkan sekitar **1–1,5 jam** di T4.
5. Hasil (grafik, kurva loss, JSON ringkasan) tersimpan di `/content/hasil` dan dapat diunduh dari panel *Files*.

**Jika runtime terputus:** jalankan lagi **Runtime → Run all**. Progres (dataset QA, adapter, jawaban, skor) disimpan di Google Drive pada folder `pilot_slm_rag`, sehingga langkah yang sudah selesai otomatis dilewati.

**Kebutuhan:** GPU dengan VRAM ≥ 15 GB (T4 16 GB cukup), koneksi internet untuk mengunduh model dari Hugging Face dan korpus dari situs UB. Pustaka utama: `transformers`, `peft`, `bitsandbytes`, `accelerate`, `sentence-transformers`, `faiss-cpu`, `pypdf`, `statsmodels`, `scipy` (diinstal otomatis di Sel 1).

## Lisensi

- **Kode** (notebook) dilisensikan di bawah [MIT License](LICENSE).
- **Laporan** (`laporan/`) dan **gambar** (`gambar/`) adalah karya tugas mata kuliah milik penulis, © 2026 Rusdiansyah Alief Prasetya. Boleh dibaca dan dikutip dengan menyebutkan sumber, tetapi tidak boleh disalin atau dikumpulkan ulang sebagai karya orang lain.
- Korpus Peraturan Rektor UB No. 82 Tahun 2024 adalah dokumen publik milik Universitas Brawijaya dan tidak disertakan di repositori ini; notebook mengunduhnya langsung dari sumber resmi. Kutipan pendek dari peraturan tersebut muncul di file hasil sebagai bukti jawaban.
- Model Qwen2.5 dan multilingual-e5-base tunduk pada lisensinya masing-masing.

## Sitasi

```
Prasetya, R. A. (2026). Pengaruh Fine-Tuning Domain-Spesifik pada Small Language Model
terhadap Factuality, Faithfulness, dan Hallucination dalam Sistem Retrieval-Augmented
Generation (Studi Kasus: Layanan Informasi Akademik FILKOM UB). Mini Project Metodologi
Penelitian dan Penulisan Ilmiah, Fakultas Ilmu Komputer, Universitas Brawijaya.
```
