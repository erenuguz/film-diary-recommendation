"""Compare one-film retrieval methods on collections and fixed thematic examples."""

import argparse
from collections import Counter, defaultdict
from datetime import date
from random import Random
from statistics import fmean, median
from time import perf_counter

from film_diary_recommendation.content_based.candidate_catalog import iter_film_candidate_indexes


BUDGETS = (10, 50, 100)
CUTOFF = date(2026, 12, 24)
METHODS = {
    "overview": ("overview", 0.35, 0, 0, 20, 0),
    "keywords": ("keywords", 0.35, 0, 0, 20, 0),
    "hybrid_035": ("hybrid", 0.35, 0, 0, 20, 0),
    "hybrid_070": ("hybrid", 0.70, 0, 0, 20, 0),
    "overview_genre": ("overview", 0.35, 0.25, 0, 20, 0),
    "hybrid_genre": ("hybrid", 0.35, 0.25, 0, 20, 0),
}
THEMES = {
    157336: {286217, 49047, 62},  # Interstellar: spaceflight and survival
    329865: {686, 840, 828},  # Arrival: contact with alien intelligence
    419430: {458723, 762504, 12223},  # Get Out: social horror
    77: {11324, 4553, 1124},  # Memento: memory and unreliable perception
    150540: {508442, 508439, 354912},  # Inside Out: family animation about identity and loss
    496243: {42506, 491584, 505192},  # Parasite: class and domestic power
}
EXAMPLES = (157336, 329865, 419430, 77, 150540, 496243, 346648)
DEVELOPMENT_THEMES = {
    **THEMES,
    137: {137113, 587792, 440021},  # Groundhog Day: time loops
    244786: {44214, 821427, 1791},  # Whiplash: destructive pursuit of mastery
    807: {1949, 11423, 146233},  # Se7en: obsessive investigations
    354912: {228326, 508442, 313297},  # Coco: family, death and the afterlife
    318846: {50839, 44639, 65034},  # The Big Short: financial crisis
    346648: {9598, 420814, 533},  # Paddington 2: family adventure with animal leads
}
EARLIER_THEMES = {
    603: {2666, 1946, 1090},  # The Matrix: simulated realities
    152601: {264660, 795813, 6615},  # Her: intimacy and artificial companions
    37165: {2657, 11374, 1262},  # The Truman Show: constructed narratives
    76341: {9804, 20766, 20504},  # Mad Max: Fury Road: post-apocalyptic journeys
    546554: {15196, 5279, 6037},  # Knives Out: ensemble whodunits
    10681: {811, 9928, 10386},  # WALL·E: robots and environmental science fiction
    1091: {348, 9276, 11850},  # The Thing: invasive alien threat
    37799: {321697, 1016084, 310307},  # The Social Network: founders and ambition
    314365: {891, 16995, 446354},  # Spotlight: investigative journalism
    129: {14836, 12092, 508883},  # Spirited Away: crossing into a fantastical world
    60308: {200505, 21641, 14635},  # Moneyball: baseball or sports management
    17431: {75612, 593, 505948},  # Moon: isolation and technological control
}
CHECK_THEMES = {
    120467: {83666, 9428, 11545},  # The Grand Budapest Hotel: Wes Anderson's ensemble comedies
    745: {1933, 6537, 11601},  # The Sixth Sense: ghosts seen by the living
    568: {369972, 9549, 381284},  # Apollo 13: US space program
    350: {257211, 3525, 20048},  # The Devil Wears Prada: workplace and fashion comedies
    5915: {228970, 203819, 59468},  # Into the Wild: journeys and self-discovery
    582: {338, 88284, 592},  # The Lives of Others: East Germany or surveillance
    389: {881, 24226, 37257},  # 12 Angry Men: legal drama
    77338: {440472, 296096, 318121},  # The Intouchables: caregivers and companionship
    103663: {14359, 20539, 4347},  # The Hunt: accusations and their consequences
    9693: {752, 110415, 17654},  # Children of Men: speculative societies and exclusion
    2062: {212778, 24803, 18203},  # Ratatouille: cooking and aspiration
    161: {9654, 9277, 399170},  # Ocean's Eleven: team heists
}
NO_KEYWORD_THEMES = {
    674324: {8321, 157832, 67913},  # The Banshees of Inisherin
    545611: {347031, 424781, 492},  # Everything Everywhere All at Once
    965150: {394117, 749004, 901563},  # Aftersun
    666277: {76, 843, 80},  # Past Lives
    505192: {13398, 2517, 25050},  # Shoplifters
    515001: {637, 914, 203833},  # Jojo Rabbit
    600354: {284293, 86837, 8272},  # The Father
    660120: {309245, 473019, 391713},  # The Worst Person in the World
    359724: {96721, 5920, 2119},  # Ford v Ferrari
    399055: {2619, 10020, 1417},  # The Shape of Water
    492188: {12102, 46705, 10707},  # Marriage Story
    508442: {9081, 354912, 228326},  # Soul
}
BASELINE = {"genre_weight": 0.25, "keyword_weight": 0.35, "term_weight": 0,
            "cast_weight": 0, "director_weight": 0, "producer_weight": 0, "company_weight": 0,
            "preserve_no_keywords": False}
PEOPLE = {"cast_weight": 0.12, "director_weight": 0.18, "producer_weight": 0.08,
          "company_weight": 0.05}
STUDY_METHODS = {
    "baseline": BASELINE,
    "genres_only": {"method": "genres"},
    "overview_only": {"method": "overview", "genre_weight": 0},
    "keywords_only": {"method": "keywords"},
    "terms_only": {"method": "terms", "genre_weight": 0},
    "cast_only": {"method": "cast", "genre_weight": 0},
    "director_only": {"method": "director", "genre_weight": 0},
    "producer_only": {"method": "producer", "genre_weight": 0},
    "company_only": {"method": "company", "genre_weight": 0},
    "strong_genre": {**BASELINE, "genre_weight": 0.65},
    "strong_keywords": {**BASELINE, "keyword_weight": 0.65},
    "text": {**BASELINE, "genre_weight": 0.45, "term_weight": 0.35},
    "text_people": {**BASELINE, **PEOPLE, "genre_weight": 0.45, "term_weight": 0.35},
    "people_boost": {**BASELINE, **PEOPLE, "genre_weight": 0.65},
    "people_weak": {**BASELINE, **PEOPLE},
    "people_rank": {**BASELINE, **PEOPLE, "genre_weight": 0.45, "credit_mode": "rank"},
    "director_cast": {**BASELINE, "genre_weight": 0.65, "director_weight": 0.18, "cast_weight": 0.12},
    "production_only_boost": {**BASELINE, "genre_weight": 0.65, "producer_weight": 0.08, "company_weight": 0.05},
    "text_strong_keywords": {**BASELINE, **PEOPLE, "genre_weight": 0.45, "term_weight": 0.35,
                             "keyword_weight": 0.65},
    "production_policy": {**BASELINE, **PEOPLE, "genre_weight": 0.45, "term_weight": 0.35,
                          "keyword_weight": 0.65, "preserve_no_keywords": True},
    "text_strong_genre": {**BASELINE, **PEOPLE, "genre_weight": 0.65, "term_weight": 0.35},
    "text_moderate": {**BASELINE, **PEOPLE, "genre_weight": 0.45, "term_weight": 0.20},
    "text_cast_director": {**BASELINE, "genre_weight": 0.45, "term_weight": 0.35,
                           "cast_weight": 0.12, "director_weight": 0.18},
    "text_production": {**BASELINE, "genre_weight": 0.45, "term_weight": 0.35,
                        "producer_weight": 0.08, "company_weight": 0.05},
}


def collection_queries(index, count, seed, excluded_collections=()):
    groups = defaultdict(list)
    for film in index.films.values():
        if (film.collection_id and film.collection_id not in excluded_collections
                and film.release_date and film.release_date <= CUTOFF):
            groups[film.collection_id].append(film.tmdb_id)
    usable = []
    for _, members in sorted(groups.items()):
        references = [
            film_id for film_id in sorted(members)
            if {"overview", "keywords"}.issubset(index.sources_for(film_id))
        ]
        if len(members) > 1 and references:
            usable.append((members, references))
    random = Random(seed)
    queries = {}
    for members, references in random.sample(usable, min(count, len(usable))):
        reference = random.choice(references)
        queries[reference] = set(members) - {reference}
    return queries


def thematic_queries(index, themes=THEMES):
    queries = {}
    for reference, labels in themes.items():
        eligible = {
            film_id for film_id in labels
            if film_id in index.films and index.films[film_id].release_date
            and index.films[film_id].release_date <= CUTOFF
        }
        if eligible != labels:
            print(f"Eksik veya yayın tarihi uygunsuz tematik hedefler ({reference}): {sorted(labels - eligible)}")
        if reference in index.films and eligible:
            queries[reference] = eligible
            print(index.films[reference].title, "=>", ", ".join(
                index.films[film_id].title for film_id in sorted(eligible)
            ))
    return queries


def evaluate(index, queries, methods=None, *, show_changes=False, baseline_index=None):
    if methods is None:
        methods = {
            name: {**BASELINE, "method": method, "keyword_weight": keyword_weight,
                   "genre_weight": genre_weight}
            for name, (method, keyword_weight, genre_weight, _, _, _) in METHODS.items()
        }
    measurements = defaultdict(list)
    coverage_slices = defaultdict(list)
    durations = defaultdict(list)
    for reference, labels in queries.items():
        baseline = {}
        for number, (name, settings) in enumerate(methods.items()):
            start = perf_counter()
            active_index = baseline_index if number == 0 and baseline_index is not None else index
            pool = active_index.retrieve(reference, limit=max(BUDGETS), as_of=CUTOFF, **settings)
            durations[name].append((perf_counter() - start) * 1000)
            for budget in BUDGETS:
                retrieved = {candidate.film.tmdb_id for candidate in pool.candidates[:budget]}
                hits = retrieved & labels
                if number == 0:
                    baseline[budget] = hits
                measurements[name, budget].append((
                    len(hits) / len(labels), len(retrieved),
                    len(hits - baseline[budget]), len(baseline[budget] - hits),
                ))
                if show_changes and number and budget == 50:
                    gained = ", ".join(index.films[item].title for item in sorted(hits - baseline[budget]))
                    lost = ", ".join(index.films[item].title for item in sorted(baseline[budget] - hits))
                    if gained or lost:
                        print(f"{name} {index.films[reference].title} +[{gained}] -[{lost}]")
                if show_changes and budget == 50:
                    has_keywords = "keywords" in pool.available_sources
                    coverage_slices[has_keywords, name].append(len(hits) / len(labels))
    print(f"Sorgu: {len(queries)}, hedef: {sum(map(len, queries.values()))}")
    print("method,K,macro_recall,mean_pool,added_hits,lost_hits,median_query_ms")
    for (name, budget), measurements_for_budget in measurements.items():
        recalls, sizes, added, lost = zip(*measurements_for_budget)
        print(f"{name},{budget},{fmean(recalls):.4f},{fmean(sizes):.1f},"
              f"{sum(added)},{sum(lost)},{median(durations[name]):.1f}")
    for (has_keywords, name), recalls in sorted(coverage_slices.items()):
        print(f"TMDB keywords={has_keywords}, {name}, n={len(recalls)}, recall@50={fmean(recalls):.4f}")


def run(model, index, count, seed, load_seconds):
    print(f"\n{model}: {len(index.films)} film, {index.overview_count} özet, "
          f"{index.keyword_count} dolu anahtar kelime kümesi, {load_seconds:.1f} s yükleme")
    basic_sources = {
        film_id: tuple(source for source in index.sources_for(film_id) if source in ("overview", "keywords"))
        for film_id in index.films
    }
    for sources, frequency in sorted(Counter(basic_sources.values()).items()):
        print(f"{sources}: {frequency}")
    print(f"Yayın tarihi bulunmayan: {sum(not film.release_date for film in index.films.values())}")
    print("Koleksiyon hedefleri")
    evaluate(index, collection_queries(index, count, seed))
    print("Tematik hedefler")
    evaluate(index, thematic_queries(index))
    print("Örnek listeler")
    demo_ids = [film_id for film_id in EXAMPLES if film_id in index.films]
    for sources in (("overview",), ("keywords",), ()):
        film_id = next((film_id for film_id in sorted(index.films)
                        if basic_sources[film_id] == sources), None)
        if film_id is not None:
            demo_ids.append(film_id)
    for film_id in demo_ids:
        for genre_weight in (0, 0.25):
            pool = index.retrieve(film_id, limit=5, as_of=CUTOFF, **{**BASELINE, "genre_weight": genre_weight})
            titles = ", ".join(candidate.film.title for candidate in pool.candidates)
            print(f"{pool.reference.title} [{film_id}, {pool.available_sources}, "
                  f"genre={genre_weight}] => {titles}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", help="Repeat to compare multiple cached models.")
    parser.add_argument("--collections", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--study", choices=("development", "check", "no-keywords"))
    parser.add_argument("--variant", action="append", choices=tuple(STUDY_METHODS))
    parser.add_argument("--term-corpus", choices=("plot", "enriched"), default="enriched")
    parser.add_argument("--reference-model", help="Evaluate the baseline on this model in check mode.")
    args = parser.parse_args()
    if args.collections < 1:
        parser.error("--collections must be positive")
    if args.reference_model and args.study not in ("check", "no-keywords"):
        parser.error("--reference-model requires --study check or no-keywords")
    models = args.model or ["all-MiniLM-L6-v2", "all-mpnet-base-v2"]
    names = dict.fromkeys(["baseline", *(args.variant or STUDY_METHODS)])
    methods = {name: STUDY_METHODS[name] for name in names}
    include_terms = args.study and any(
        settings.get("term_weight") or settings.get("method") == "terms" for settings in methods.values()
    )
    load_names = ([args.reference_model] if args.reference_model else []) + models
    indexes = iter_film_candidate_indexes(load_names, term_corpus=args.term_corpus if include_terms else None)
    baseline_index = next(indexes) if args.reference_model else None
    for model in models:
        start = perf_counter()
        index = next(indexes)
        if args.study:
            print(f"\n{model}, {args.study}, yükleme {perf_counter() - start:.1f} s")
            for source in ("overview", "terms", "keywords", "cast", "director", "producer", "company"):
                print(f"{source}: {sum(source in index.sources_for(film_id) for film_id in index.films)}")
            collections = collection_queries(index, args.collections, args.seed)
            if args.study == "development":
                print("Koleksiyon")
                evaluate(index, collections, methods)
            elif args.study == "check":
                excluded = {index.films[film_id].collection_id for film_id in collections}
                print("Ayrı koleksiyon kontrolü")
                evaluate(index, collection_queries(index, args.collections, args.seed + 1, excluded),
                         methods, baseline_index=baseline_index)
            print("Tematik")
            if args.study == "development":
                themes = {**DEVELOPMENT_THEMES, **EARLIER_THEMES}
            elif args.study == "check":
                themes = CHECK_THEMES
            else:
                themes = {
                    film_id: labels for film_id, labels in NO_KEYWORD_THEMES.items()
                    if film_id in index.films and "keywords" not in index.sources_for(film_id)
                }
            evaluate(index, thematic_queries(index, themes), methods,
                     show_changes=args.study != "development", baseline_index=baseline_index)
        else:
            run(model, index, args.collections, args.seed, perf_counter() - start)
        del index


if __name__ == "__main__":
    main()
