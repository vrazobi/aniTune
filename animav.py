"""GUI AniTune KGQA.  Jalankan:  streamlit run animav.py --server.address localhost"""
from html import escape

import pandas as pd
import streamlit as st

import anitune_assets as A
import anitune_core as k

st.set_page_config(page_title="AniTune KGQA", page_icon=":material/movie:", layout="wide")

st.html("""
<style>
  .block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px;}
  footer {visibility: hidden;}

  /* hero */
  .hero {position: relative; display: flex; border-radius: 18px; overflow: hidden; min-height: 230px;
         margin-bottom: .4rem; box-shadow: 0 10px 30px rgba(17, 24, 39, .18);}
  .hero-grid {position: absolute; inset: 0; display: grid; grid-template-columns: repeat(12, 1fr);}
  .hero-grid img {width: 100%; height: 100%; object-fit: cover; display: block;}
  .hero-overlay {position: relative; flex: 1; display: flex; flex-direction: column; justify-content: center;
         padding: 2rem 2.4rem; color: #fff;
         background: linear-gradient(90deg, rgba(15,17,42,.95) 0%, rgba(15,17,42,.82) 42%, rgba(15,17,42,.25) 100%);}
  .hero-eyebrow {font-size: .74rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: #A5B4FC;}
  .hero-title {font-size: 2.6rem; font-weight: 800; line-height: 1.05; margin: .25rem 0 .45rem 0; color: #fff;}
  .hero-sub {max-width: 560px; font-size: .98rem; line-height: 1.5; color: #E0E7FF; margin: 0;}
  @media (max-width: 640px) {.block-container {padding-top: 3.6rem;}
         .hero-overlay {padding: 1.5rem 1.2rem;
         background: linear-gradient(180deg, rgba(15,17,42,.9) 0%, rgba(15,17,42,.8) 100%);}
         .hero-title {font-size: 2rem;} .hero-grid {grid-template-columns: repeat(6, 1fr);}}

  /* kartu poster */
  .pcard {position: relative;}
  .pcard img {width: 100%; aspect-ratio: 2 / 3; object-fit: cover; border-radius: 12px; display: block;
         box-shadow: 0 4px 14px rgba(17, 24, 39, .15); background: #E5E7EB;}
  .pscore {position: absolute; top: 8px; left: 8px; background: rgba(15,17,42,.85); color: #FDE68A;
         font-size: .76rem; font-weight: 700; padding: 2px 8px; border-radius: 999px;}
  .pkind {position: absolute; top: 8px; right: 8px; background: rgba(79,70,229,.92); color: #fff;
         font-size: .7rem; font-weight: 600; padding: 2px 8px; border-radius: 999px;}
  .ptitle {font-weight: 650; font-size: .9rem; line-height: 1.3; margin: .55rem 0 .1rem 0;
         display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; min-height: 2.35rem;}
  .pmeta {color: #6B7280; font-size: .76rem; margin-bottom: .35rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}

  /* jawaban */
  .answer {font-size: 1.08rem; line-height: 1.65; margin: .4rem 0 .2rem 0;}
  [data-testid="stMetricValue"] {font-size: 1.5rem;}
  [data-testid="stMetricLabel"] p {color: #6B7280;}

  /* detail */
  .dposter {width: 100%; border-radius: 14px; box-shadow: 0 8px 24px rgba(17,24,39,.2);}
  .chips span {display: inline-block; background: #EEF2FF; color: #4338CA; font-size: .78rem; font-weight: 600;
         padding: 3px 10px; border-radius: 999px; margin: 0 6px 6px 0;}
  .facts {display: grid; grid-template-columns: max-content 1fr; gap: .3rem 1rem; font-size: .9rem; margin: .6rem 0;}
  .facts b {color: #6B7280; font-weight: 500;}
  .chars {display: grid; grid-template-columns: repeat(auto-fill, minmax(96px, 1fr)); gap: .9rem; margin-top: .4rem;}
  .char img {width: 100%; aspect-ratio: 3 / 4; object-fit: cover; border-radius: 10px; display: block;}
  .char div {font-size: .78rem; font-weight: 600; margin-top: .3rem; line-height: 1.2;}
  .char small {color: #6B7280; font-size: .7rem;}
</style>
""")


@st.cache_resource(show_spinner="Memuat knowledge graph, indeks vektor, dan model...")
def resources():
    g = k.load_graph()
    names = k.display_names(g)
    docs = k.verbalize(g)
    emb = k.make_embeddings()
    vs = k.build_index(docs, emb)
    llm = k.make_llm()
    warm = k.warm_up(llm, emb)  # model langsung dimuat ke memori, pertanyaan pertama tidak menunggu
    catalog = A.load_catalog(g, names)
    return g, names, docs, vs, llm, warm, catalog


g, names, docs, vs, llm, warm, catalog = resources()
by_popularity = sorted(catalog.values(), key=lambda a: a.popularity or 10**9)

# ------------------------------------------------------------------ sidebar
MODES = {
    "Hybrid (otomatis)": ("hybrid", "Router memilih pendekatan, lalu beralih bila jawaban tidak ditemukan."),
    "Pendekatan 1.2: Text-to-SPARQL": ("sparql", "LLM menulis kueri SPARQL yang dijalankan langsung di graf."),
    "Pendekatan 2: RAG vektor": ("rag", "Kalimat hasil verbalisasi KG yang paling mirip dipakai sebagai konteks."),
    "Bandingkan keduanya": ("both", "Text-to-SPARQL dan RAG vektor ditampilkan berdampingan."),
    "Tanpa KG (baseline)": ("plain", "LLM menjawab tanpa knowledge graph, sebagai pembanding."),
}
LABEL = {"sparql": ("Text-to-SPARQL", ":material/database:", "blue"),
         "rag": ("RAG vektor", ":material/hub:", "violet"),
         "plain": ("Tanpa KG", ":material/psychology:", "gray")}

with st.sidebar:
    st.markdown("### :material/tune: Pengaturan")
    choice = st.radio("Cara menjawab", list(MODES), captions=[v[1] for v in MODES.values()])
    mode = MODES[choice][0]
    top_k = st.slider("Top-k dokumen (RAG)", 2, 12, 6, disabled=mode in ("sparql", "plain"),
                      help="Jumlah kalimat terdekat dari Chroma yang diberikan ke LLM sebagai konteks.")
    st.divider()
    st.markdown("**Sistem**")
    st.caption(f"LLM · `{k.LLM_MODEL}`  \nEmbedding · `{k.EMBED_MODEL}`  \nVector store · Chroma (kosinus)  \n"
               f"Model siap dalam {warm:.0f} detik")
    if st.button("Bangun ulang indeks", icon=":material/refresh:", use_container_width=True):
        with st.spinner("Membangun ulang indeks Chroma..."):
            k.build_index(docs, k.make_embeddings(), rebuild=True)
        st.toast("Indeks Chroma dibangun ulang.", icon=":material/check_circle:")
    st.caption("Poster dan gambar karakter: MyAnimeList, via anime-dataset-2023.")


@st.cache_data(show_spinner=False, max_entries=200)
def ask(mode: str, question: str, top_k: int):
    """Jawaban disimpan per (mode, pertanyaan, top-k): pertanyaan yang diulang saat demo langsung muncul."""
    if mode == "sparql":
        return k.answer_sparql(g, llm, question, names)
    if mode == "rag":
        return k.answer_rag(vs, llm, question, k=top_k)
    if mode == "hybrid":
        return k.answer_hybrid(g, vs, llm, question, names, k=top_k)
    return k.answer_plain(llm, question)


# ------------------------------------------------------------------ komponen aset
def img(url: str, cls: str = "", alt: str = "") -> str:
    return (f'<img class="{cls}" src="{escape(url)}" alt="{escape(alt)}" loading="lazy" '
            f'referrerpolicy="no-referrer">') if url else ""


def meta_line(an: A.Anime) -> str:
    bits = [an.season.split(",")[0] if an.season else "", f"{an.episodes} eps" if an.episodes else ""]
    bits += an.genres[:2]
    return " · ".join(b for b in bits if b)


@st.dialog("Detail anime", width="large")
def show_detail(iri: str):
    an = catalog[iri]
    left, right = st.columns([1, 2.7], gap="large")
    with left:
        st.html(img(an.poster, "dposter", an.title))
    with right:
        st.markdown(f"### {an.title}")
        if an.english and an.english != an.title:
            st.caption(an.english)
        badges = f":violet-badge[{an.kind}]"
        if an.score:
            badges += f" :orange-badge[:material/star: {an.score:.2f}]"
        if an.popularity:
            badges += f" :blue-badge[:material/trending_up: Populer #{an.popularity}]"
        st.markdown(badges)
        facts = [("Studio", ", ".join(an.studios)), ("Musim", an.season), ("Tayang", an.aired),
                 ("Episode", str(an.episodes or "")), ("Sumber", an.source), ("Status", an.status)]
        st.html('<div class="facts">' + "".join(f"<b>{escape(a)}</b><span>{escape(b)}</span>"
                                                 for a, b in facts if b) + "</div>"
                + '<div class="chips">' + "".join(f"<span>{escape(x)}</span>" for x in an.genres) + "</div>")
        if an.synopsis:
            st.markdown("**Sinopsis**")
            st.write(an.synopsis if len(an.synopsis) < 900 else an.synopsis[:900].rsplit(" ", 1)[0] + "…")
    if an.characters:
        st.markdown("**Karakter**")
        st.html('<div class="chars">' + "".join(
            f'<div class="char">{img(c["image"], "", c["name"])}<div>{escape(c["name"])}</div>'
            f'<small>{"Utama" if c["role"] == "Main" else "Pendukung"}</small></div>'
            for c in an.characters) + "</div>")


def poster_grid(items: list[A.Anime], key: str, cols: int = 6):
    for start in range(0, len(items), cols):
        row = st.columns(cols, gap="small")
        for col, an in zip(row, items[start:start + cols]):
            with col:
                score = f'<span class="pscore">★ {an.score:.2f}</span>' if an.score else ""
                st.html(f'<div class="pcard">{img(an.poster, "", an.title)}{score}'
                        f'<span class="pkind">{escape(an.kind)}</span></div>'
                        f'<div class="ptitle" title="{escape(an.title)}">{escape(an.title)}</div>'
                        f'<div class="pmeta">{escape(meta_line(an))}</div>')
                if st.button("Detail", key=f"{key}-{an.iri}", icon=":material/info:", use_container_width=True):
                    show_detail(an.iri)


# ------------------------------------------------------------------ hero
st.html('<div class="hero"><div class="hero-grid">'
        + "".join(img(a.poster, "", a.title) for a in by_popularity[:12]) + "</div>"
        + '<div class="hero-overlay"><div class="hero-eyebrow">Knowledge Graph Question Answering</div>'
        + '<div class="hero-title">AniTune</div>'
        + '<p class="hero-sub">Tanya jawab tentang anime, studio, genre, musim tayang, skor, dan jumlah episode, '
        + "dijawab dari knowledge graph RDF dengan LLM lokal.</p></div></div>")

m1, m2, m3, m4 = st.columns(4)
for col, label, value in ((m1, "Anime", f"{len(catalog)}"), (m2, "Triple RDF", f"{len(g):,}".replace(",", ".")),
                          (m3, "Dokumen terindeks", f"{len(docs)}"), (m4, "Model LLM", k.LLM_MODEL)):
    with col.container(border=True):
        st.metric(label, value)

# ------------------------------------------------------------------ pertanyaan
SAMPLES = [
    "Anime apa saja yang diproduksi oleh studio MAPPA beserta skor ratingnya?",
    "Sebutkan anime bergenre Action dengan ratingScore di atas 8.5!",
    "Anime bertipe tvSeries apa saja yang memiliki episodeCount lebih dari 50?",
    "Anime apa saja yang tayang pada musim Fall 2022?",
    "Ceritakan tentang anime Cowboy Bebop.",
    "Studio apa yang memproduksi Jujutsu Kaisen dan kapan tayangnya?",
]


def use_sample():
    if st.session_state.get("sample"):
        st.session_state["q"] = st.session_state["sample"]


with st.container(border=True):
    with st.form("ask", border=False):
        c_in, c_btn = st.columns([6, 1], vertical_alignment="bottom")
        question = c_in.text_input("Pertanyaan", key="q",
                                   placeholder="Contoh: Anime apa saja yang tayang pada musim Fall 2022?")
        submitted = c_btn.form_submit_button("Tanya", type="primary", icon=":material/send:", use_container_width=True)
    st.pills("Coba contoh", SAMPLES, key="sample", on_change=use_sample)

if submitted and question.strip():
    st.session_state["last"] = (mode, question.strip(), top_k)
elif submitted:
    st.toast("Tulis pertanyaan terlebih dahulu.", icon=":material/info:")


# ------------------------------------------------------------------ tampilan jawaban
def answer_card(r: k.QAResult, title: str | None = None):
    with st.container(border=True):
        if title:
            st.markdown(f"**{title}**")
        name, icon, color = LABEL[r.approach]
        badges = f":{color}-badge[{icon} {name}] :gray-badge[:material/schedule: {r.seconds:.1f} detik]"
        if r.route:
            path = r.route.replace("sparql", "SPARQL").replace("rag", "RAG").replace("->", "→")
            badges += f" :green-badge[:material/alt_route: Jalur {path}]"
        st.markdown(badges)

        empty = r.approach == "sparql" and (r.table is None or r.table.empty)
        if empty:
            st.warning(r.answer, icon=":material/search_off:")
        else:
            st.html(f'<div class="answer">{escape(r.answer)}</div>')

        if r.approach == "sparql":
            n = 0 if r.table is None else len(r.table)
            t_q, t_tab = st.tabs([":material/code: SPARQL", f":material/table_rows: Hasil kueri ({n} baris)"])
            with t_q:
                st.code(r.sparql, language="sparql")
                failed = [a for a in r.attempts if a["error"]]
                if failed:
                    st.caption(f"{len(r.attempts)} percobaan · ditolak: " + "; ".join(a["error"][:90] for a in failed))
            with t_tab:
                if n:
                    st.dataframe(r.table, use_container_width=True, hide_index=True)
                else:
                    st.caption("Tidak ada baris.")
        elif r.approach == "rag":
            (t_ctx,) = st.tabs([f":material/article: Konteks dari Chroma (top-{len(r.context)})"])
            with t_ctx:
                st.dataframe(pd.DataFrame(r.context, columns=["Kalimat", "Jarak kosinus", "Tipe"]),
                             use_container_width=True, hide_index=True,
                             column_config={"Jarak kosinus": st.column_config.NumberColumn(format="%.3f", width="small"),
                                            "Tipe": st.column_config.TextColumn(width="small")})
        else:
            st.caption("Jawaban ini tidak memakai knowledge graph, sehingga bisa saja tidak akurat.")


def anime_in(results: list[k.QAResult]) -> list[A.Anime]:
    found: list[A.Anime] = []
    for r in results:
        if r.approach == "plain":
            continue  # jawaban tanpa KG tidak dijadikan rujukan aset
        for an in A.mentioned(catalog, r.answer, r.table if r.approach == "sparql" else None):
            if an not in found:
                found.append(an)
    return found[:12]


if "last" in st.session_state:
    l_mode, l_q, l_k = st.session_state["last"]
    st.markdown(f"#### {l_q}")
    if l_mode != mode or l_k != top_k:
        st.caption("Pengaturan berubah sejak pertanyaan ini diajukan. Tekan **Tanya** untuk menjawab ulang.")
    if l_mode == "both":
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.spinner("Menjalankan Text-to-SPARQL..."):
                r1 = ask("sparql", l_q, l_k)
                answer_card(r1, "Pendekatan 1.2 · Text-to-SPARQL")
        with c2:
            with st.spinner("Menjalankan RAG vektor..."):
                r2 = ask("rag", l_q, l_k)
                answer_card(r2, "Pendekatan 2 · RAG vektor")
        results = [r1, r2]
    else:
        if l_mode == "hybrid":
            first = "Text-to-SPARQL" if k.route(l_q) == "sparql" else "RAG vektor"
            st.caption(f"Router memilih **{first}** lebih dulu; pendekatan lain dipakai bila jawaban tidak ditemukan.")
        with st.spinner("Menyusun jawaban..."):
            r = ask(l_mode, l_q, l_k)
            answer_card(r)
        results = [r]

    shown = anime_in(results)
    if shown:
        st.markdown(f"##### :material/movie: Anime dalam jawaban · {len(shown)}")
        poster_grid(shown, "ans")
else:
    st.info("Pilih cara menjawab di sidebar, lalu ketik pertanyaan atau klik salah satu contoh.",
            icon=":material/lightbulb:")

# ------------------------------------------------------------------ katalog
st.space("medium")
st.markdown("### :material/explore: Jelajahi katalog")
genres = sorted({x for a in catalog.values() for x in a.genres})
f1, f2, f3 = st.columns([2, 2, 1], vertical_alignment="bottom")
sort_by = f1.segmented_control("Urutkan", ["Terpopuler", "Skor tertinggi", "Episode terbanyak"],
                               default="Terpopuler", key="sort")
genre = f2.selectbox("Genre", ["Semua genre"] + genres, key="genre")
n_show = f3.selectbox("Tampilkan", [12, 24, 48], key="n_show")
items = [a for a in catalog.values() if genre == "Semua genre" or genre in a.genres]
key_fn = {"Skor tertinggi": lambda a: -(a.score or 0), "Episode terbanyak": lambda a: -(a.episodes or 0)}
items.sort(key=key_fn.get(sort_by or "Terpopuler", lambda a: a.popularity or 10**9))
st.caption(f"{len(items)} anime" + ("" if genre == "Semua genre" else f" bergenre {genre}"))
poster_grid(items[:n_show], "cat")

# ------------------------------------------------------------------ detail teknis
st.space("medium")
with st.expander("Dokumen hasil verbalisasi KG", icon=":material/description:"):
    types = sorted({d.metadata["type"] for d in docs})
    pick = st.segmented_control("Tipe", ["Semua"] + types, default="Semua", label_visibility="collapsed")
    rows = [(d.metadata["type"], d.page_content) for d in docs if pick in (None, "Semua") or d.metadata["type"] == pick]
    st.dataframe(pd.DataFrame(rows, columns=["Tipe", "Kalimat"]), use_container_width=True, hide_index=True,
                 column_config={"Tipe": st.column_config.TextColumn(width="small")})
st.caption(f"Graf: {k.MERGED_KG_FILE.name} · Semua model berjalan lokal melalui Ollama · "
           "Poster dan gambar karakter dari MyAnimeList.")
