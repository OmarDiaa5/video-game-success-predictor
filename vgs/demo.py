"""Demo games for the app and the presentation.

Real demo games are rows of the held-out test split (grouped by title, see train.split), so the
model never trained on them; they keep their real sales next to the prediction. "What-if" games
are made up and have no real outcome. Run `python -m vgs.demo` to rebuild app/demo_games.json
with the current default models; the app and tests only read that file.
"""
import json

import numpy as np
import pandas as pd

from . import config as C
from . import predict as P

DEMO_FILE = C.ROOT / "app" / "demo_games.json"

# (group, platform, year, title in the test set, why it is here)
REAL_PICKS = [
    ("hit", "Wii", 2007, "Super Mario Galaxy", "Famous Nintendo franchise with a 97 critic score."),
    ("hit", "PS4", 2015, "Call of Duty: Black Ops 3", "Annual shooter sequel from a big publisher."),
    ("hit", "PS3", 2010, "Red Dead Redemption", "Big-budget Rockstar game with a 95 critic score."),
    ("hit", "PS4", 2015, "Fallout 4", "Open-world RPG sequel with a strong franchise record."),
    ("hit", "3DS", 2014, "Pokemon Omega Ruby/Pokemon Alpha Sapphire", "No critic score at all, and the model still says hit."),
    ("not_hit", "PC", 2007, "Crysis", "Great reviews (91) but PC-only games rarely reach 1M in this data."),
    ("not_hit", "PC", 2008, "Fallout 3", "Sold 0.98M on PC, just under the hit line; the model is not close to calling it a hit."),
    ("not_hit", "X360", 2012, "Resident Evil: Operation Raccoon City", "Spin-off with weak reviews (52)."),
    ("not_hit", "PC", 2012, "XCOM: Enemy Unknown", "Critically loved strategy game on PC; modest sales."),
    ("miss", "X360", 2013, "Minecraft", "Honest miss: the Xbox 360 version sold 9.2M but the model saw a new game with no track record."),
    ("miss", "X360", 2009, "Brutal Legend", "Honest miss, borderline: 0.97M real sales, so a hair under the hit line."),
]

# Made-up games, clearly labelled. Inputs only use fields the app and API accept.
WHAT_IFS = [
    dict(id="whatif_franchise", title="Big-publisher shooter sequel", note="What-if: a yearly sequel from a major publisher.",
         inputs=dict(name="Call of Duty: Next Front", platform="PS4", year=2016, genre="Shooter", publisher="Activision",
                     developer="Infinity Ward", rating="M", critic_score=82, critic_count=75, n_platforms=3,
                     release_month=11)),
    dict(id="whatif_niche", title="Small-publisher niche puzzle game", note="What-if: unknown publisher, no franchise, no reviews.",
         inputs=dict(name="Pixel Pond", platform="PC", year=2016, genre="Puzzle", publisher="Tiny Pixel Games",
                     developer="Tiny Pixel Games", rating="E", critic_score=None, critic_count=None, n_platforms=1,
                     release_month=3)),
    dict(id="whatif_nintendo", title="Nintendo platformer, holiday release", note="What-if: first-party platformer shipped in November.",
         inputs=dict(name="Super Star Run 2", platform="3DS", year=2016, genre="Platform", publisher="Nintendo",
                     developer="Nintendo", rating="E", critic_score=84, critic_count=60, n_platforms=1,
                     release_month=11)),
]


def _clean(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def _inputs(row) -> dict:
    d = {c: _clean(row.get(c)) for c in C.INPUT_COLUMNS}
    for c in ["year", "critic_score", "critic_count", "n_platforms", "release_month"]:
        if d[c] is not None:
            d[c] = int(d[c])
    return d


def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s.lower()).strip("_")


def build() -> list[dict]:
    test = pd.read_csv(C.PROCESSED_DIR / "test_set.csv")
    games = []
    for group, plat, year, name, why in REAL_PICKS:
        hit = test[(test["name"] == name) & (test["platform"] == plat) & (test["year"] == year)]
        if len(hit) != 1:
            raise ValueError(f"{name} ({plat}, {year}) matched {len(hit)} test rows")
        r = hit.iloc[0]
        games.append(dict(id=f"{_slug(name)}_{plat.lower()}", kind="real", group=group, title=name, note=why,
                          inputs=_inputs(r), real_sales_millions=round(float(r["global_sales"]), 2),
                          real_hit=int(r["is_hit"])))
    for w in WHAT_IFS:
        games.append(dict(id=w["id"], kind="whatif", group="whatif", title=w["title"], note=w["note"],
                          inputs=w["inputs"], real_sales_millions=None, real_hit=None))
    out, _ = P.predict(pd.DataFrame([g["inputs"] for g in games]))
    for g, (_, r) in zip(games, out.iterrows()):
        g["expected"] = dict(hit_probability=float(r["hit_probability"]), predicted_hit=int(r["predicted_hit"]),
                             predicted_sales_millions=float(r["predicted_sales_millions"]),
                             segment=r["segment"], threshold=round(float(r["threshold"]), 4),
                             regression_model=r["regression_model"], classification_model=r["classification_model"])
        g["correct"] = None if g["real_hit"] is None else bool(g["expected"]["predicted_hit"] == g["real_hit"])
    return games


def load() -> list[dict]:
    return json.loads(DEMO_FILE.read_text(encoding="utf-8"))


def summary(games: list[dict]) -> tuple[int, int]:
    """(correct, total) over the games that have a real outcome."""
    real = [g for g in games if g["correct"] is not None]
    return sum(g["correct"] for g in real), len(real)


if __name__ == "__main__":
    data = build()
    DEMO_FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    ok, n = summary(data)
    print(f"Wrote {DEMO_FILE} ({len(data)} games, model correct on {ok} of {n} real games)")
    for g in data:
        e, i = g["expected"], g["inputs"]
        print(f"{g['title'][:42]:42} {i['platform']:5} {i['year']} p={e['hit_probability']:.3f} "
              f"{'HIT' if e['predicted_hit'] else 'no '} pred={e['predicted_sales_millions']:.2f}M "
              f"real={g['real_sales_millions']} real_hit={g['real_hit']} correct={g['correct']}")
