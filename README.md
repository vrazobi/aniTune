# AniTune KGQA

Tanya jawab tentang anime di atas knowledge graph RDF dengan LLM lokal (Ollama).

## Cara menjawab

| Mode | Cara kerja |
|---|---|
| Hybrid (otomatis) | Router memilih Text-to-SPARQL untuk pertanyaan daftar/angka dan RAG untuk pertanyaan deskriptif, lalu beralih bila jawaban tidak ditemukan. |
| Pendekatan 1.2: Text-to-SPARQL | LLM menulis kueri SPARQL yang dijalankan langsung di graf, lalu hasilnya dirangkum. |
| Pendekatan 2: RAG vektor | KG diverbalisasi menjadi kalimat, di-embed ke Chroma, dan kalimat paling mirip dipakai sebagai konteks. |
| Bandingkan keduanya | Text-to-SPARQL dan RAG ditampilkan berdampingan. |
| Tanpa KG (baseline) | LLM menjawab tanpa knowledge graph, sebagai pembanding. |

## Menjalankan

Prasyarat: [Ollama](https://ollama.com) dan [uv](https://docs.astral.sh/uv/).

```powershell
ollama pull qwen2.5:3b
ollama pull qwen3-embedding:0.6b
powershell -ExecutionPolicy Bypass -File run_app.ps1
```

Skrip membuat virtual environment Python 3.13, memasang `requirements.txt`, lalu membuka aplikasi di
http://localhost:8502. Pemuatan pertama membangun indeks Chroma (beberapa menit di CPU); berikutnya
indeks dibaca dari `chroma_db/`.

## Berkas

| Berkas | Isi |
|---|---|
| `animav.py` | Antarmuka Streamlit |
| `anitune_core.py` | Pemuatan graf, Text-to-SPARQL, verbalisasi + RAG (Chroma), baseline, hybrid |
| `anitune_assets.py` | Katalog anime untuk tampilan (data KG + poster/karakter) |
| `build_assets.py` | Membuat `assets/anime_assets.json` dari `datasetanime/` |
| `anime.ttl`, `animap_out.ttl`, `anime_full_kg.ttl` | Ontologi, hasil populasi, dan graf gabungan |
| `normalizer.py` | Pembersihan dataset CSV sebelum dipetakan ke RDF |

Poster dan gambar karakter berasal dari MyAnimeList melalui anime-dataset-2023.
