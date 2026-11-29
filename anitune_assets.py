"""Katalog anime untuk tampilan: data dari KG + poster/karakter dari assets/anime_assets.json."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import rdflib

import anitune_core as k

ASSETS_FILE = Path(__file__).resolve().parent / "assets" / "anime_assets.json"
TYPE_NAME = {k.AN.tvSeries: "TV", k.AN.animeMovie: "Film", k.AN.ova: "OVA"}


@dataclass
class Anime:
    iri: str
    anime_id: int
    title: str
    english: str = ""
    kind: str = "Anime"
    score: float | None = None
    episodes: int | None = None
    popularity: int | None = None
    season: str = ""
    aired: str = ""
    status: str = ""
    source: str = ""
    synopsis: str = ""
    genres: list[str] = field(default_factory=list)
    studios: list[str] = field(default_factory=list)
    poster: str = ""
    characters: list[dict] = field(default_factory=list)


def _num(v, cast):
    try:
        return cast(str(v))
    except (TypeError, ValueError):
        return None


def load_catalog(g: rdflib.Graph, names: dict[str, str]) -> dict[str, Anime]:
    """{iri: Anime} untuk semua anime yang punya judul."""
    assets = json.loads(ASSETS_FILE.read_text(encoding="utf-8")) if ASSETS_FILE.exists() else {}
    cat: dict[str, Anime] = {}
    for a in g.subjects(k.AN.hasTitle, None):
        v = lambda p: g.value(a, p)  # noqa: E731
        aid = _num(v(k.AN.animeId), int) or 0
        kinds = [TYPE_NAME[t] for t in g.objects(a, rdflib.RDF.type) if t in TYPE_NAME]
        asset = assets.get(str(aid), {})
        cat[str(a)] = Anime(
            iri=str(a), anime_id=aid, title=str(v(k.AN.hasTitle)),
            english=str(v(k.AN.hasEnglishTitle) or ""),
            kind=kinds[0] if kinds else "Anime",
            score=_num(v(k.AN.ratingScore), float), episodes=_num(v(k.AN.episodeCount), int),
            popularity=_num(v(k.AN.popularityRank), int),
            season=", ".join(sorted({k.name_of(names, o) for o in g.objects(a, k.AN.airedInSeason)})),
            aired=str(v(k.AN.airedDate) or ""), status=str(v(k.AN.airingStatus) or ""),
            source=str(v(k.AN.sourceMaterial) or ""), synopsis=str(v(k.AN.synopsis) or ""),
            genres=sorted({k.name_of(names, o) for o in g.objects(a, k.AN.hasGenre)}),
            studios=sorted({k.name_of(names, o) for o in g.objects(a, k.AN.producedByStudio)}),
            poster=asset.get("poster", ""), characters=asset.get("characters", []),
        )
    return cat


def _title_pattern(title: str) -> re.Pattern:
    return re.compile(r"(?<![\w])" + re.escape(title.lower()) + r"(?![\w])")


def mentioned(cat: dict[str, Anime], answer: str = "", table: pd.DataFrame | None = None,
              limit: int = 12) -> list[Anime]:
    """Anime yang muncul di tabel hasil SPARQL (sel yang sama persis dengan judul) atau disebut
    di teks jawaban. Urutan mengikuti kemunculan; judul pendek (< 4 huruf) diabaikan di teks."""
    by_title = {}
    for an in cat.values():
        by_title.setdefault(an.title.lower(), an)
        if an.english:
            by_title.setdefault(an.english.lower(), an)
    found: list[Anime] = []

    def add(an):
        if an not in found:
            found.append(an)

    if table is not None and not table.empty:
        for row in table.astype(str).itertuples(index=False):
            for cell in row:
                if cell.lower() in by_title:
                    add(by_title[cell.lower()])
    text = answer.lower()
    hits = []
    for t, an in by_title.items():
        if len(t) >= 4:
            m = _title_pattern(t).search(text)
            if m:
                hits.append((m.start(), -len(t), an))
    for _, _, an in sorted(hits, key=lambda h: (h[0], h[1])):
        add(an)
    return found[:limit]
