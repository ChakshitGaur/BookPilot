"""HTTP API for the recommender.

Run:  uvicorn recsys.api:create_app --factory
The model file comes from RECSYS_ARTIFACT (default artifacts/recommender.joblib); build it with
`python -m recsys.artifacts`.
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from recsys.service import Recommender

DEFAULT_ARTIFACT = "artifacts/recommender.joblib"


class Book(BaseModel):
    rank: int
    title: str
    author: str | None = None
    year: int | None = None
    similarity: float | None = None
    readers: int | None = None
    rated: int | None = None
    rating: float | None = None
    cover: str | None = None
    because: str | None = None
    genres: list[str] = Field(default_factory=list, description="Up to three genres, from Open Library's subject tags.")
    pages: int | None = None
    description: str | None = None
    subjects: list[str] = Field(default_factory=list)
    new: bool = Field(False, description="Published since the reader data ends; matched by author and genre, not by the model.")


class Recommendations(BaseModel):
    books: list[Book]


class HistoryRequest(BaseModel):
    titles: list[str] = Field(default_factory=list, max_length=200, description="Books the person has read; may be empty.")
    k: int = Field(10, ge=1, le=50)
    niche: float = Field(0.0, ge=0, le=1, description="0 = as measured; towards 1 moves well-known books down (see docs/niche.md).")
    year_from: int | None = Field(None, ge=0, le=3000, description="Only books published in or after this year.")
    year_to: int | None = Field(None, ge=0, le=3000, description="Only books published in or before this year.")
    hide: list[str] = Field(default_factory=list, max_length=100, description="Books the person is not interested in; they and their other editions are left out.")
    genre: str | None = Field(None, max_length=60, description="Only books of this genre (see GET /genres).")
    dislike: list[str] = Field(default_factory=list, max_length=100, description="Books the person did not like; they are left out with their other editions and the author's other books, and are not used as starting points.")


class HistoryResponse(BaseModel):
    matched: list[str]
    unrecognised: list[str]
    books: list[Book]
    more_by_authors: list[Book] = Field(default_factory=list, description="Books by the same authors that the model does not rank.")
    newer: list[Book] = Field(default_factory=list, description="Books published since 2005, matched by author and genre.")


class BookDetail(BaseModel):
    book: Book
    in_model: bool
    similar: list[Book]
    more_by_author: list[Book]
    newer: list[Book] = Field(default_factory=list)


class SimilarResponse(BaseModel):
    title: str
    books: list[Book]


class Suggestion(BaseModel):
    title: str
    author: str | None = None
    year: int | None = None


class Suggestions(BaseModel):
    suggestions: list[Suggestion]


class Health(BaseModel):
    status: str
    readers: int
    titles: int


def create_app(recommender=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.recommender = recommender or Recommender.load(os.environ.get("RECSYS_ARTIFACT", DEFAULT_ARTIFACT))
        yield

    app = FastAPI(title="BookPilot recommender", version="2.0", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def home():
        return RedirectResponse("/docs")

    @app.get("/health", response_model=Health)
    def health():
        rec = app.state.recommender
        return Health(status="ok", readers=len(rec.readers), titles=len(rec.items))

    @app.get("/recommend/user/{reader_id}", response_model=Recommendations)
    def recommend_for_reader(reader_id: int, k: int = Query(10, ge=1, le=50), niche: float = Query(0.0, ge=0, le=1),
                             year_from: int | None = Query(None, ge=0, le=3000), year_to: int | None = Query(None, ge=0, le=3000),
                             genre: str | None = Query(None, max_length=60)):
        try:
            return Recommendations(books=app.state.recommender.for_reader(reader_id, k, niche, year_from, year_to, genre))
        except KeyError:
            raise HTTPException(404, f"Reader {reader_id} is not in the training data. POST their books to /recommend/history instead.")

    @app.post("/recommend/history", response_model=HistoryResponse)
    def recommend_for_history(request: HistoryRequest):
        rec = app.state.recommender
        matched, unknown, books = rec.for_history(request.titles, request.k, request.niche, request.year_from, request.year_to,
                                                  hide=request.hide, dislike=request.dislike, genre=request.genre)
        return HistoryResponse(matched=matched, unrecognised=unknown, books=books,
                               newer=rec.newer_picks(matched, 8, request.genre, request.hide, request.dislike),
                               more_by_authors=[] if request.genre else rec.more_from_authors(matched, hide=request.hide, dislike=request.dislike))

    @app.get("/similar", response_model=SimilarResponse)
    def similar(title: str = Query(min_length=1), k: int = Query(10, ge=1, le=50)):
        found = app.state.recommender.similar(title, k)
        if found is None:
            raise HTTPException(404, f'No book matches "{title}".')
        return SimilarResponse(title=found[0], books=found[1])

    @app.get("/book", response_model=BookDetail)
    def book(title: str = Query(min_length=1, max_length=300), k: int = Query(8, ge=1, le=20)):
        found = app.state.recommender.book_detail(title, k)
        if found is None:
            raise HTTPException(404, f'No book matches "{title[:100]}".')
        return BookDetail(**found)

    @app.get("/suggest", response_model=Suggestions)
    def suggest(q: str = Query(default="", max_length=200), k: int = Query(8, ge=1, le=20)):
        return Suggestions(suggestions=app.state.recommender.suggest(q, k))

    @app.get("/genres", response_model=list[str])
    def genres():
        """The genres books can be filtered by, biggest first."""
        return app.state.recommender.genre_list

    @app.get("/popular", response_model=Recommendations)
    def popular(k: int = Query(10, ge=1, le=50)):
        return Recommendations(books=app.state.recommender.popular(k))

    return app
