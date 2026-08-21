"""Pydantic API contracts shared with the frontend."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AuthRequest(StrictModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=6, max_length=128)


class AuthResponse(StrictModel):
    token: str
    user_id: int
    username: str


class PreferenceRequest(StrictModel):
    preference_text: str = Field(default="", max_length=1000)


class RatingRequest(StrictModel):
    movie_id: int
    rating: float = Field(ge=1, le=5)


class RoomJoinRequest(StrictModel):
    code: str = Field(min_length=6, max_length=6)


class ConstraintRequest(StrictModel):
    preferred_genres: list[str] = Field(default_factory=list, max_length=19)
    excluded_genres: list[str] = Field(default_factory=list, max_length=19)
    max_runtime: float | None = Field(default=None, gt=0, le=600)
    excluded_movie_ids: list[int] = Field(default_factory=list)


class RecommendRequest(StrictModel):
    strategy: str = Field(default="average_without_misery")
    threshold: float = Field(default=2.5, ge=1, le=5)
    top_k: int = Field(default=10, ge=1, le=20)


class VoteRequest(StrictModel):
    movie_id: int
