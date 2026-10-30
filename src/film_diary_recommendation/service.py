"""Yerelde çalışan, MovieLens kullanıcıları için öneri mikroservisi."""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

from .config import DATA_DIR, MODELS_DIR
from .data import file_sha256, load_movielens, validate_data
from .recommend import recommend
from .storage import load_experiment, restore_split


def load_service_state():
    data_dir = Path(os.environ.get("FILM_DIARY_DATA_DIR", str(DATA_DIR)))
    model_dir = Path(os.environ.get(
        "FILM_DIARY_MODEL_DIR", str(MODELS_DIR / "mf_16_boyut_epoch_25")
    ))
    ratings, movies = load_movielens(data_dir)
    validate_data(ratings, movies)
    model, mappings, metadata = load_experiment(model_dir)
    train, _, _ = restore_split(ratings, mappings, model, metadata,
                                file_sha256(data_dir / "ratings.dat"))
    return {"model": model, "mappings": mappings, "metadata": metadata,
            "train": train, "movies": movies}


def create_app(loader=load_service_state):
    @asynccontextmanager
    async def lifespan(app):
        # Yalnızca yükleme yapılır; HTTP isteğinde model eğitilmez.
        app.state.recommender = loader()
        yield

    app = FastAPI(title="Film Diary Recommendation", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        state = app.state.recommender
        return {"status": "ok", "model_loaded": True,
                "dimension": int(state["model"]["kullanici_vektorleri"].shape[1]),
                "selected_epoch": state["metadata"]["secilen_epoch"]}

    @app.get("/recommendations/{user_id}")
    def recommendations(user_id: int, limit: int = Query(default=10, ge=1, le=50)):
        state = app.state.recommender
        if user_id not in state["mappings"]["kullanici_id_to_index"]:
            raise HTTPException(status_code=404, detail="Modelde bu kullanıcı bulunmuyor.")
        try:
            rows = recommend(state["model"], state["mappings"], state["train"],
                             state["movies"], user_id, limit)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return {"user_id": user_id, "selected_epoch": state["metadata"]["secilen_epoch"],
                "items": rows.to_dict(orient="records")}

    return app


app = create_app()
