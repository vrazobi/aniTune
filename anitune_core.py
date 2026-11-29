"""
AniTune KGQA - Question Answering atas Knowledge Graph anime dengan LLM lokal.

  Pendekatan 1.2  pertanyaan -> SPARQL (dibuat LLM) -> dijalankan di KG -> jawaban
  Pendekatan 2    KG -> kalimat (verbalisasi) -> embedding -> Chroma
                  pertanyaan -> embedding -> k kalimat terdekat -> konteks -> jawaban
  Baseline        LLM menjawab tanpa KG
  Hybrid          router memilih pendekatan, lalu fallback ke pendekatan lain bila gagal

LLM       : qwen2.5:3b              (Ollama)
Embedding : qwen3-embedding:0.6b    (Ollama)
Vector DB : Chroma (persisten di folder chroma_db)
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import rdflib
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings

# ------------------------------------------------------------------ konfigurasi
BASE_DIR = Path(__file__).resolve().parent
SCHEMA_FILE = BASE_DIR / "anime.ttl"
POPULATED_FILE = BASE_DIR / "animap_out.ttl"
MERGED_KG_FILE = BASE_DIR / "anime_full_kg.ttl"
CHROMA_DIR = BASE_DIR / "chroma_db"

OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = os.environ.get("ANITUNE_LLM", "qwen2.5:3b")
EMBED_MODEL = os.environ.get("ANITUNE_EMBED", "qwen3-embedding:0.6b")
KEEP_ALIVE = 1800  # detik; model tetap di memori di antara pertanyaan

A = "http://example.org/anime#"
AN = rdflib.Namespace(A)
STANDARD_PREFIXES = """PREFIX : <http://example.org/anime#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
"""


@dataclass
class QAResult:
    approach: str
    question: str
    answer: str
    seconds: float
    sparql: str = ""
    table: pd.DataFrame | None = None
    attempts: list = field(default_factory=list)
    context: list = field(default_factory=list)
    route: str = ""


# ------------------------------------------------------------------ model
def make_llm() -> ChatOllama:
    return ChatOllama(
        base_url=OLLAMA_URL,
        model=LLM_MODEL,
        temperature=0,        # deterministik: pertanyaan yang sama -> SPARQL yang sama
        repeat_penalty=1.0,   # SPARQL wajib mengulang token (?anime, ;, :) - penalti merusak sintaks
        num_predict=250,
        keep_alive=KEEP_ALIVE,
        stop=["```", "\n\nQuestion:", "Explanation:"],
    )


class QwenEmbeddings(OllamaEmbeddings):
    """qwen3-embedding dianjurkan memakai instruksi pada sisi kueri saja."""
    instruction: str = "Given a question about anime, retrieve the facts that answer the question"

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(f"Instruct: {self.instruction}\nQuery: {text}")


def make_embeddings() -> QwenEmbeddings:
    return QwenEmbeddings(base_url=OLLAMA_URL, model=EMBED_MODEL, keep_alive=KEEP_ALIVE)


def warm_up(llm, emb) -> float:
    """Muat kedua model ke memori sebelum pertanyaan pertama."""
    t0 = time.time()
    llm.invoke("Jawab satu kata: siap?")
    emb.embed_query("siap")
    return time.time() - t0


# ------------------------------------------------------------------ graf
def load_graph() -> rdflib.Graph:
    g = rdflib.Graph()
    if MERGED_KG_FILE.exists():
        g.parse(MERGED_KG_FILE, format="turtle")
    else:
        for f in (SCHEMA_FILE, POPULATED_FILE):
            if f.exists():
                g.parse(f, format="turtle")
        g.serialize(destination=MERGED_KG_FILE, format="turtle")
    return g


def humanize(iri: str) -> str:
    """:studioMappa -> 'Mappa', :genreSciFi -> 'Sci Fi' (dipakai bila entitas tak berlabel)."""
    local = str(iri).split("#")[-1]
    local = re.sub(r"^(studio|genre|season|producer|licensor|agent|char|song)", "", local)
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", local).strip() or str(iri)


def display_names(g: rdflib.Graph) -> dict[str, str]:
    names = {str(s): str(o) for s, o in g.subject_objects(rdflib.RDFS.label)}
    names.update({str(s): str(o) for s, o in g.subject_objects(AN.hasTitle)})
    return names


def name_of(names: dict[str, str], iri) -> str:
    return names.get(str(iri)) or humanize(iri)


# ------------------------------------------------------------------ Pendekatan 1.2: Text-to-SPARQL
PROMPT_SPARQL = """Write ONE valid SPARQL SELECT query for the Anime Knowledge Graph.
Do NOT write explanations or markdown backticks. Stop immediately after the closing brace }}.

Prefixes:
PREFIX : <http://example.org/anime#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

Classes: :anime, :tvSeries, :animeMovie, :ova, :studio, :genre, :producer, :licensor, :releaseSeason
Object Properties: :producedByStudio, :hasGenre, :hasProducer, :licensedBy, :airedInSeason
Datatype Properties: :hasTitle, :ratingScore, :episodeCount, :popularityRank, :scoreRank, :airingStatus, :sourceMaterial
Labels: :studio, :genre, :producer, :licensor, :releaseSeason have rdfs:label.
Meaning: "skor"/"rating" = :ratingScore (decimal, e.g. 8.62). :scoreRank and :popularityRank are
ranking positions (integer, 1 = best). :episodeCount = jumlah episode.
Rules: use ONLY the property names listed above. Never invent IRIs such as :studioX or :Fall2022;
put a variable (?studio, ?genre, ?season) there and match its rdfs:label with FILTER(CONTAINS(LCASE(STR(?name)), "...")).

Example 1:
Question: Anime apa saja yang diproduksi oleh studio Bones beserta skor ratingnya?
PREFIX : <http://example.org/anime#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?title ?score WHERE {{
    ?anime :producedByStudio ?studio ; :hasTitle ?title ; :ratingScore ?score .
    ?studio rdfs:label ?name .
    FILTER(CONTAINS(LCASE(STR(?name)), "bones"))
}}

Example 2:
Question: Sebutkan anime bergenre Comedy dengan ratingScore di atas 8!
PREFIX : <http://example.org/anime#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?title ?score WHERE {{
    ?anime :hasGenre ?genre ; :hasTitle ?title ; :ratingScore ?score .
    ?genre rdfs:label ?name .
    FILTER(CONTAINS(LCASE(STR(?name)), "comedy") && ?score > 8)
}}

Example 3:
Question: Film anime (animeMovie) apa saja yang popularityRank-nya di bawah 100?
PREFIX : <http://example.org/anime#>
SELECT ?title ?rank WHERE {{
    ?anime a :animeMovie ; :hasTitle ?title ; :popularityRank ?rank .
    FILTER(?rank < 100)
}}

Example 4:
Question: Anime apa saja yang tayang pada musim Spring 2023?
PREFIX : <http://example.org/anime#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?title WHERE {{
    ?anime :airedInSeason ?season ; :hasTitle ?title .
    ?season rdfs:label ?name .
    FILTER(CONTAINS(LCASE(STR(?name)), "spring 2023"))
}}

Question: {question}
SPARQL:"""

RETRY_SUFFIX = """
Your previous query failed with this error: {error}
Previous query:
{query}
Write a corrected query.
SPARQL:"""


def clean_sparql(text: str) -> str:
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text.strip())
    match = re.search(r"(PREFIX\s+.*|SELECT\s+.*)", text, re.DOTALL | re.IGNORECASE)
    query = match.group(1).strip() if match else text.strip()
    # Model kecil sering salah menulis PREFIX (mis. lupa ">" di akhir IRI), jadi baris
    # PREFIX dari LLM dibuang dan diganti prefix baku graf ini.
    query = re.sub(r"(?im)^\s*PREFIX\s+[^\n]*\n?", "", query).strip()
    # Label di graf berupa literal polos ("MAPPA"); rdflib tidak menyamakannya dengan
    # "MAPPA"^^xsd:string yang kadang ditulis LLM, sehingga hasilnya kosong.
    query = re.sub(r'("(?:[^"\\]|\\.)*")\^\^(?:xsd:string|<http://www\.w3\.org/2001/XMLSchema#string>)',
                   r"\1", query)
    return STANDARD_PREFIXES + query


def run_sparql(g: rdflib.Graph, query: str, names: dict[str, str]) -> pd.DataFrame:
    """Jalankan kueri; IRI diganti nama tampilan agar tabel dan konteks LLM mudah dibaca."""
    res = g.query(query)
    cols = [str(v) for v in res.vars]
    rows = [[name_of(names, v) if isinstance(v, rdflib.URIRef) else ("" if v is None else str(v))
             for v in row] for row in res]
    return pd.DataFrame(rows, columns=cols).drop_duplicates()


def verbalize_table(llm, question: str, table: pd.DataFrame, max_rows: int = 15) -> str:
    # Model 3B cenderung menolak jika baris disebut "data/hasil kueri" (syarat pertanyaan
    # tidak tertulis di baris). Menyajikannya sebagai jawaban yang benar lalu meminta
    # parafrase membuat verbalisasi tetap setia pada fakta graf.
    facts = "\n".join("- " + ", ".join(f"{c}: {v}" for c, v in zip(table.columns, row))
                      for row in table.head(max_rows).itertuples(index=False))
    more = f"\n(dan {len(table) - max_rows} item lainnya)" if len(table) > max_rows else ""
    prompt = (f"Pertanyaan: {question}\n\n"
              f"Jawaban yang benar menurut knowledge graph anime:\n{facts}{more}\n\n"
              "Tulis ulang jawaban di atas menjadi satu atau dua kalimat bahasa Indonesia yang "
              "menyebutkan semua item tersebut. Jangan menambah atau mengurangi fakta.\nKalimat jawaban:")
    return llm.invoke(prompt).content.strip()


def answer_sparql(g, llm, question: str, names: dict[str, str], max_tries: int = 2) -> QAResult:
    """Buat SPARQL; bila gagal di-parse/dijalankan, minta LLM memperbaikinya dengan pesan error."""
    t0 = time.time()
    prompt = PROMPT_SPARQL.format(question=question)
    attempts, query, table = [], "", None
    for _ in range(max_tries):
        query = clean_sparql(llm.invoke(prompt).content)
        try:
            table = run_sparql(g, query, names)
            attempts.append({"query": query, "error": ""})
            break
        except Exception as e:  # noqa: BLE001 - error parser/eksekusi dikirim balik ke LLM
            err = str(e).splitlines()[0][:200]
            attempts.append({"query": query, "error": err})
            prompt = PROMPT_SPARQL.format(question=question) + RETRY_SUFFIX.format(error=err, query=query)
    if table is None:
        ans = "Kueri SPARQL yang dibuat LLM gagal dijalankan."
    elif table.empty:
        ans = "Kueri berhasil dijalankan, tetapi tidak ditemukan data yang cocok di knowledge graph."
    else:
        ans = verbalize_table(llm, question, table)
    return QAResult("sparql", question, ans, time.time() - t0, sparql=query, table=table, attempts=attempts)


# ------------------------------------------------------------------ Pendekatan 2: RAG vektor
def verbalize(g: rdflib.Graph) -> list[Document]:
    """Ubah KG menjadi kalimat berbahasa Indonesia: satu dokumen per anime, ditambah dokumen
    ringkasan per studio, genre, dan musim tayang (agar pertanyaan daftar tetap bisa dijawab)."""
    names = display_names(g)
    kind = {AN.tvSeries: "serial TV", AN.animeMovie: "film anime", AN.ova: "OVA"}
    docs: list[Document] = []

    def add(text: str, subject: str, typ: str):
        docs.append(Document(page_content=text, metadata={"subject": subject, "type": typ},
                             id=f"{typ}:{len(docs)}"))

    def objs(s, p) -> list[str]:
        return sorted({name_of(names, o) for o in g.objects(s, p)})

    def val(s, p) -> str:
        o = g.value(s, p)
        return "" if o is None else str(o)

    by = {"studio": {}, "genre": {}, "musim": {}}
    for a in sorted(set(g.subjects(AN.hasTitle, None)), key=str):
        title = val(a, AN.hasTitle)
        types = [kind[t] for t in g.objects(a, rdflib.RDF.type) if t in kind]
        s = f"{title} adalah {types[0] if types else 'anime'}"
        eng = val(a, AN.hasEnglishTitle)
        if eng and eng != title:
            s += f" (judul Inggris: {eng})"
        studios, genres, seasons = objs(a, AN.producedByStudio), objs(a, AN.hasGenre), objs(a, AN.airedInSeason)
        if studios:
            s += f" produksi studio {', '.join(studios)}"
        s += "."
        if seasons:
            s += f" Tayang pada musim {', '.join(seasons)}."
        if val(a, AN.airedDate):
            s += f" Tanggal tayang: {val(a, AN.airedDate)}."
        if val(a, AN.episodeCount):
            s += f" Jumlah episode {val(a, AN.episodeCount)}."
        if genres:
            s += f" Genre: {', '.join(genres)}."
        if val(a, AN.ratingScore):
            s += f" Skor rating {val(a, AN.ratingScore)} (peringkat skor {val(a, AN.scoreRank) or '-'})."
        if val(a, AN.popularityRank):
            s += f" Peringkat popularitas {val(a, AN.popularityRank)}."
        if val(a, AN.sourceMaterial):
            s += f" Diadaptasi dari {val(a, AN.sourceMaterial)}."
        if val(a, AN.airingStatus):
            s += f" Status: {val(a, AN.airingStatus)}."
        producers, licensors = objs(a, AN.hasProducer), objs(a, AN.licensedBy)
        if producers:
            s += f" Produser: {', '.join(producers)}."
        if licensors:
            s += f" Pemegang lisensi: {', '.join(licensors)}."
        syn = val(a, AN.synopsis)
        if syn:
            first = re.split(r"(?<=[.!?])\s", syn, maxsplit=1)[0]
            s += f" Sinopsis singkat: {first[:300]}"
        add(s, str(a), "Anime")
        for key, vals in (("studio", studios), ("genre", genres), ("musim", seasons)):
            for v in vals:
                by[key].setdefault(v, []).append(title)

    for key, groups in by.items():
        for label, titles in sorted(groups.items()):
            label_txt = {"studio": f"Studio {label} memproduksi",
                         "genre": f"Genre {label} mencakup",
                         "musim": f"Pada musim {label} tayang"}[key]
            add(f"{label_txt} {len(titles)} anime: {', '.join(sorted(titles))}.", label, key.capitalize())
    return docs


def collection_name(model: str) -> str:
    return "anitune_" + re.sub(r"[^a-zA-Z0-9]+", "_", model)


def build_index(docs: list[Document], embeddings, rebuild: bool = False) -> Chroma:
    vs = Chroma(collection_name=collection_name(embeddings.model), embedding_function=embeddings,
                persist_directory=str(CHROMA_DIR), collection_metadata={"hnsw:space": "cosine"})
    if rebuild or vs._collection.count() != len(docs):
        existing = vs.get()["ids"]
        if existing:
            vs.delete(ids=existing)
        vs.add_documents(docs, ids=[d.id for d in docs])
    return vs


RAG_PROMPT = """Kamu adalah asisten anime. Jawab pertanyaan dalam Bahasa Indonesia secara singkat,
hanya berdasarkan fakta pada konteks. Jika konteks tidak memuat jawabannya, katakan bahwa
informasinya tidak tersedia di knowledge graph. Jangan menambah fakta dari luar konteks.

Konteks:
{context}

Pertanyaan: {question}
Jawaban:"""


def answer_rag(vs: Chroma, llm, question: str, k: int = 6) -> QAResult:
    t0 = time.time()
    hits = vs.similarity_search_with_score(question, k=k)
    ctx = [(d.page_content, round(float(score), 4), d.metadata.get("type", "")) for d, score in hits]
    context = "\n".join(f"- {c}" for c, _, _ in ctx)
    ans = llm.invoke(RAG_PROMPT.format(context=context, question=question)).content
    return QAResult("rag", question, ans.strip(), time.time() - t0, context=ctx)


# ------------------------------------------------------------------ baseline
def answer_plain(llm, question: str) -> QAResult:
    t0 = time.time()
    ans = llm.invoke("Jawab pertanyaan berikut dalam Bahasa Indonesia secara singkat.\n\n"
                     f"Pertanyaan: {question}\nJawaban:").content
    return QAResult("plain", question, ans.strip(), time.time() - t0)


# ------------------------------------------------------------------ hybrid
# Pertanyaan daftar, hitungan, atau perbandingan angka diarahkan ke SPARQL: pencarian vektor
# top-k tidak bisa membandingkan angka dan memotong daftar yang lebih panjang dari k.
AGGREGATE = re.compile(r"\b(apa saja|sebutkan|daftar|berapa|jumlah|total|lebih dari|kurang dari|di atas|"
                       r"di bawah|paling|tertinggi|terendah|terbanyak|rata-rata|minimal|maksimal|semua|"
                       r"seluruh)\b", re.I)
NOT_FOUND = re.compile(r"tidak (ada|tersedia|ditemukan|terdapat)|tidak memuat|tidak diketahui", re.I)


def route(question: str) -> str:
    return "sparql" if AGGREGATE.search(question) else "rag"


def needs_fallback(r: QAResult) -> bool:
    """SPARQL gagal bila kuerinya gagal atau hasilnya kosong; RAG gagal bila jawabannya
    menyatakan informasi tidak tersedia."""
    if r.approach == "sparql":
        return r.table is None or r.table.empty
    return bool(NOT_FOUND.search(r.answer))


def pick(first: QAResult, second: QAResult) -> QAResult:
    if not needs_fallback(second):
        return second
    return second if first.approach == "sparql" and first.table is None else first


def answer_hybrid(g, vs, llm, question: str, names: dict[str, str], k: int = 6) -> QAResult:
    t0 = time.time()
    first = route(question)
    run = {"sparql": lambda: answer_sparql(g, llm, question, names),
           "rag": lambda: answer_rag(vs, llm, question, k=k)}
    r = run[first]()
    path = first
    if needs_fallback(r):
        second = "rag" if first == "sparql" else "sparql"
        r = pick(r, run[second]())
        path = f"{first} -> {second}"
    r.route, r.seconds = path, time.time() - t0
    return r
