import json
import re
import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def make_session(token):
    if not token:
        raise ValueError("TMDB_READ_ACCESS_TOKEN bulunamadı.")
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}", "accept": "application/json"})
    retry = Retry(
        total=4, backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"], respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch_movie(tmdb_id, session, cache_dir, delay=0.1):
    path = Path(cache_dir) / f"{int(tmdb_id)}_en.json"
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("id") == int(tmdb_id) and (
                payload.get("_http_status") == 404 or "overview" in payload
            ):
                return payload
        except (ValueError, OSError):
            pass
    time.sleep(delay)
    response = session.get(
        f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}",
        params={"language": "en-US"}, timeout=(10, 45),
    )
    if response.status_code in [401, 403]:
        raise PermissionError("TMDB erişimi reddedildi; token ve hesap erişimini kontrol et.")
    if response.status_code == 404:
        payload = {"id": int(tmdb_id), "_http_status": 404}
    else:
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("id") != int(tmdb_id) or "overview" not in payload:
            raise ValueError(f"Beklenmeyen TMDB yanıtı: {tmdb_id}")
    write_json(path, payload)
    return payload


def imdb_id(value):
    if pd.isna(value) or not str(value).strip():
        return None
    value = str(value).strip().removeprefix("tt")
    return "tt" + value.zfill(7)


def inspect_movie(row, payload, download_error=None):
    result = {
        "movieId": int(row["movieId"]), "tmdbId": row["tmdbId"],
        "movielens_adi": row["title"], "film_adi": None, "ozet": "",
        "beklenen_imdb": imdb_id(row["imdbId"]), "gelen_imdb": None,
        "movielens_yili": None, "tmdb_yili": None,
        "turler": "[]", "durum": "İndirilemedi",
    }
    blocked = row.get("eslestirme_durumu") in ["IMDb farklı", "TMDB'de bulunamadı"]
    if pd.isna(row["tmdbId"]):
        result["durum"] = "TMDB kimliği eksik"
    elif blocked:
        result["durum"] = "Önceki kontrolde belirsiz"
    elif download_error:
        result["durum"] = download_error
    elif payload is not None:
        if payload.get("_http_status") == 404:
            result["durum"] = "TMDB'de bulunamadı"
            return result
        result.update(
            film_adi=payload.get("title") or payload.get("original_title"),
            ozet=(payload.get("overview") or "").strip(),
            gelen_imdb=payload.get("imdb_id") or None,
            turler=json.dumps([g["id"] for g in payload.get("genres", [])]),
        )
        match = re.search(r"\((\d{4})\)\s*$", str(row["title"]))
        year = (payload.get("release_date") or "")[:4]
        result["movielens_yili"] = int(match[1]) if match else None
        result["tmdb_yili"] = int(year) if year.isdigit() else None
        if not result["beklenen_imdb"] or not result["gelen_imdb"]:
            result["durum"] = "IMDb eksik"
        elif result["beklenen_imdb"] != result["gelen_imdb"]:
            result["durum"] = "IMDb farklı"
        elif result["movielens_yili"] is None or result["tmdb_yili"] is None:
            result["durum"] = "Yıl eksik"
        elif result["movielens_yili"] != result["tmdb_yili"]:
            result["durum"] = "Yıl farklı"
        elif not result["ozet"]:
            result["durum"] = "Özet eksik"
        else:
            result["durum"] = "Uygun"
    return result


def collect_catalog(catalog, session, cache_dir, output_dir, progress_every=250):
    if catalog["movieId"].duplicated().any():
        raise ValueError("Tekrarlı MovieLens kimliği var.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    completed = False
    try:
        for count, (_, row) in enumerate(catalog.iterrows(), start=1):
            payload, error = None, None
            blocked = row.get("eslestirme_durumu") in ["IMDb farklı", "TMDB'de bulunamadı"]
            if pd.notna(row["tmdbId"]) and not blocked:
                try:
                    payload = fetch_movie(int(row["tmdbId"]), session, cache_dir)
                except PermissionError:
                    raise
                except (requests.RequestException, ValueError, OSError) as exception:
                    error = f"İndirme hatası: {type(exception).__name__}"
            records.append(inspect_movie(row, payload, error))
            if count % progress_every == 0:
                print(f"İşlenen kayıt: {count}/{len(catalog)}", flush=True)
        completed = True
    except KeyboardInterrupt:
        print("Durduruldu. İndirilen JSON dosyaları korundu.")
    finally:
        audit = pd.DataFrame(records)
        if not audit.empty:
            suitable = audit.loc[audit["durum"] == "Uygun"]
            duplicates = suitable["tmdbId"].duplicated(keep=False)
            audit.loc[suitable.index[duplicates], "durum"] = "Tekrarlı TMDB içeriği"
        else:
            audit = pd.DataFrame(columns=["movieId", "tmdbId", "durum"])
        temporary = output_dir / "katalog_kontrolu.csv.tmp"
        audit.to_csv(temporary, index=False)
        temporary.replace(output_dir / "katalog_kontrolu.csv")
        if not completed:
            audit.loc[audit["durum"] == "Uygun", "durum"] = "Toplama tamamlanmadı"
        suitable = audit.loc[audit["durum"] == "Uygun"].copy()
        temporary = output_dir / "uygun_filmler.csv.tmp"
        suitable.to_csv(temporary, index=False)
        temporary.replace(output_dir / "uygun_filmler.csv")
        write_json(output_dir / "toplama_durumu.json", {
            "tamamlandi": completed, "katalog_kaydi": len(catalog),
            "islenen_kayit": len(records), "uygun_kayit": len(suitable),
            "dil": "en-US", "yil_kurali": "Aynı yıl; farklı veya eksik yıl incelemeye ayrılır.",
            "uygunluk": "IMDb ve yıl eşleşiyor, İngilizce özet dolu, TMDB kimliği tekil.",
        })
    return audit
