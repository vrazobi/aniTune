"""Ambil URL poster dan karakter untuk setiap anime di KG dari dataset CSV.

Hasil: assets/anime_assets.json  {anime_id: {"poster": url, "characters": [{name, role, image}]}}
Jalankan ulang bila KG berubah:  .venv\\Scripts\\python.exe build_assets.py
"""
import csv
import json
from pathlib import Path

import pandas as pd

import anitune_core as k

BASE = Path(__file__).resolve().parent
DATA = BASE / "datasetanime"
OUT = BASE / "assets" / "anime_assets.json"
MAX_CHARS = 8


def nice_name(name: str) -> str:
    """'Gojou, Satoru' -> 'Satoru Gojou' (format MAL: Nama belakang, Nama depan)."""
    parts = [p.strip() for p in str(name).split(",")]
    return " ".join(reversed(parts)) if len(parts) == 2 else str(name)


def main():
    g = k.load_graph()
    ids = {int(o) for o in g.objects(None, k.AN.animeId)}

    anime = pd.read_csv(DATA / "anime-dataset-2023.csv", quoting=csv.QUOTE_MINIMAL, on_bad_lines="skip",
                        usecols=["anime_id", "Image URL"])
    anime = anime[anime.anime_id.isin(ids) & anime["Image URL"].astype(str).str.startswith("http")]
    posters = dict(zip(anime.anime_id, anime["Image URL"]))

    links = pd.read_csv(DATA / "anime_characters.csv")
    ent = pd.read_csv(DATA / "entities.csv")
    chars = (links[links.anime_id.isin(ids)]
             .merge(ent[ent.entity_type == "character"], left_on="character_id", right_on="entity_id")
             .dropna(subset=["name", "image_url"])
             .drop_duplicates(["anime_id", "character_id"]))
    chars["main"] = chars.role.eq("Main")
    chars = chars.sort_values(["anime_id", "main"], ascending=[True, False])

    assets = {}
    for aid in sorted(ids):
        cs = chars[chars.anime_id == aid].head(MAX_CHARS)
        assets[str(aid)] = {
            "poster": posters.get(aid, ""),
            "characters": [{"name": nice_name(r.name), "role": r.role, "image": r.image_url}
                           for r in cs.itertuples()],
        }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(assets, ensure_ascii=False, indent=1), encoding="utf-8")
    n_post = sum(1 for a in assets.values() if a["poster"])
    n_char = sum(1 for a in assets.values() if a["characters"])
    print(f"{OUT.name}: {len(assets)} anime, {n_post} poster, {n_char} dengan karakter")


if __name__ == "__main__":
    main()
