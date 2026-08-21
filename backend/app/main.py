"""CineMatch FastAPI MVP: onboarding, rooms, recommendation and voting."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware

from .db import Database, json_list
from .recommendation_service import build_recommendations
from .schemas import (
    AuthRequest,
    AuthResponse,
    ConstraintRequest,
    PreferenceRequest,
    RatingRequest,
    RecommendRequest,
    VoteRequest,
)
from .security import hash_password, new_room_code, new_token, verify_password


DEMO_MOVIES = [
    (1, "Cuộc Phiêu Lưu Ánh Sao", ["Adventure", "Comedy"], 2023, 105, "Nhóm bạn bước vào chuyến phiêu lưu ngoài không gian."),
    (2, "Mật Mã Cuối Cùng", ["Action", "Thriller"], 2022, 116, "Một điệp viên giải mã âm mưu trước thời hạn."),
    (3, "Ngày Mưa Ở Sài Gòn", ["Romance", "Drama"], 2021, 98, "Câu chuyện tình cảm nhẹ nhàng giữa thành phố."),
    (4, "Bếp Nhà Có Ma", ["Comedy", "Horror"], 2020, 92, "Gia đình phát hiện vị khách kỳ lạ trong căn bếp."),
    (5, "Robot Biết Cười", ["Animation", "Comedy", "Sci-Fi"], 2024, 89, "Một robot học cách trở thành bạn của con người."),
    (6, "Vệt Sáng", ["Sci-Fi", "Mystery"], 2023, 112, "Nhà khoa học điều tra tín hiệu bí ẩn từ bầu trời."),
    (7, "Đường Đua Mùa Hè", ["Action", "Comedy"], 2019, 110, "Những người bạn tham gia cuộc đua xuyên Việt."),
    (8, "Khoảng Lặng", ["Drama", "Music"], 2022, 124, "Nghệ sĩ trẻ tìm lại cảm hứng sau biến cố."),
    (9, "Thám Tử Bất Đắc Dĩ", ["Comedy", "Mystery"], 2021, 101, "Một nhân viên văn phòng vô tình phá án."),
    (10, "Rừng Đêm", ["Horror", "Thriller"], 2023, 108, "Nhóm du khách lạc trong khu rừng bị bỏ quên."),
    (11, "Những Ngày Xanh", ["Family", "Comedy"], 2020, 95, "Gia đình cùng nhau sửa lại ngôi nhà cũ."),
    (12, "Biển Gọi", ["Adventure", "Drama"], 2024, 118, "Thủy thủ trẻ vượt qua chuyến đi nhiều thử thách."),
]


def _seed_movies(db: Database) -> None:
    if db.query_one("SELECT id FROM movies LIMIT 1"):
        return
    with db.transaction() as connection:
        connection.executemany(
            """INSERT INTO movies(id,title,genres_json,year,runtime,overview,poster_url)
               VALUES(?,?,?,?,?,?,?)""",
            [(mid, title, json.dumps(genres), year, runtime, overview, "") for mid, title, genres, year, runtime, overview in DEMO_MOVIES],
        )


def _seed_artifact_movies(db: Database, artifact_path: str) -> None:
    from cinematch.recommendation.artifacts import load_hybrid_artifact

    if db.query_one("SELECT id FROM movies LIMIT 1"):
        return
    catalog = load_hybrid_artifact(artifact_path)["catalog_object"]
    with db.transaction() as connection:
        connection.executemany(
            """INSERT INTO movies(id,title,genres_json,year,runtime,overview,poster_url)
               VALUES(?,?,?,?,?,?,?)""",
            [
                (
                    int(catalog.movie_ids[index]), catalog.titles[index],
                    json.dumps([name for genre_index, name in enumerate(catalog.genre_names) if catalog.genres[index, genre_index] > 0]),
                    None, float(catalog.runtimes[index]) or None, catalog.overviews[index], "",
                )
                for index in range(catalog.n_items)
            ],
        )


def create_app(database_path: str | Path | None = None) -> FastAPI:
    db_path = database_path or os.getenv("CINEMATCH_DB_PATH", "data/cinematch.db")
    db = Database(db_path)
    db.initialize()
    artifact_path = os.getenv("CINEMATCH_ARTIFACT", "").strip()
    if artifact_path and Path(artifact_path).exists():
        _seed_artifact_movies(db, artifact_path)
    else:
        _seed_movies(db)
    app = FastAPI(title="CineMatch API", version="0.1.0")
    app.state.db = db
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[value.strip() for value in os.getenv("CINEMATCH_CORS", "http://localhost:5173").split(",")],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def current_user(authorization: str | None = Header(default=None)):
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing bearer token")
        token = authorization.split(" ", 1)[1].strip()
        row = db.query_one(
            "SELECT users.* FROM sessions JOIN users ON users.id=sessions.user_id WHERE token=?", (token,)
        )
        if row is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid session")
        return row

    def room_by_id(room_id: int):
        room = db.query_one("SELECT * FROM rooms WHERE id=?", (room_id,))
        if room is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Room not found")
        return room

    def require_member(room_id: int, user_id: int):
        row = db.query_one("SELECT * FROM room_members WHERE room_id=? AND user_id=?", (room_id, user_id))
        if row is None:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "You are not a room member")
        return row

    @app.get("/health")
    def health():
        return {"status": "ok", "version": app.version}

    @app.post("/auth/register", response_model=AuthResponse, status_code=201)
    def register(payload: AuthRequest):
        try:
            password_hash = hash_password(payload.password)
            with db.transaction() as connection:
                cursor = connection.execute(
                    "INSERT INTO users(username,password_hash) VALUES(?,?)",
                    (payload.username, password_hash),
                )
                user_id = int(cursor.lastrowid)
                token = new_token()
                connection.execute("INSERT INTO sessions(token,user_id) VALUES(?,?)", (token, user_id))
        except ValueError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
        except Exception as exc:
            if "UNIQUE" in str(exc):
                raise HTTPException(status.HTTP_409_CONFLICT, "Username already exists") from exc
            raise
        return AuthResponse(token=token, user_id=user_id, username=payload.username)

    @app.post("/auth/login", response_model=AuthResponse)
    def login(payload: AuthRequest):
        row = db.query_one("SELECT * FROM users WHERE username=?", (payload.username,))
        if row is None or not verify_password(payload.password, row["password_hash"]):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid username or password")
        token = new_token()
        with db.transaction() as connection:
            connection.execute("INSERT INTO sessions(token,user_id) VALUES(?,?)", (token, row["id"]))
        return AuthResponse(token=token, user_id=row["id"], username=row["username"])

    @app.get("/me")
    def me(user=Depends(current_user)):
        rating_count = db.query_one("SELECT COUNT(*) count FROM ratings WHERE user_id=?", (user["id"],))["count"]
        return {
            "id": user["id"], "username": user["username"],
            "preference_text": user["preference_text"],
            "onboarding_complete": bool(user["onboarding_complete"]), "rating_count": rating_count,
        }

    @app.get("/movies")
    def movies(limit: int = Query(default=50, ge=1, le=500), offset: int = Query(default=0, ge=0)):
        rows = db.query_all("SELECT * FROM movies ORDER BY id LIMIT ? OFFSET ?", (limit, offset))
        return [
            {
                "id": row["id"], "title": row["title"], "genres": json_list(row["genres_json"]),
                "year": row["year"], "runtime": row["runtime"], "overview": row["overview"],
                "poster_url": row["poster_url"],
            }
            for row in rows
        ]

    def refresh_onboarding(connection, user_id: int) -> None:
        row = connection.execute(
            """SELECT users.preference_text, COUNT(ratings.movie_id) rating_count
               FROM users LEFT JOIN ratings ON ratings.user_id=users.id
               WHERE users.id=? GROUP BY users.id""", (user_id,),
        ).fetchone()
        complete = bool(row and row["preference_text"].strip() and int(row["rating_count"]) >= 5)
        connection.execute("UPDATE users SET onboarding_complete=? WHERE id=?", (int(complete), user_id))

    @app.put("/users/me/preferences")
    def update_preferences(payload: PreferenceRequest, user=Depends(current_user)):
        with db.transaction() as connection:
            connection.execute("UPDATE users SET preference_text=? WHERE id=?", (payload.preference_text.strip(), user["id"]))
            refresh_onboarding(connection, user["id"])
        return {"ok": True}

    @app.post("/ratings")
    def rate(payload: RatingRequest, user=Depends(current_user)):
        if db.query_one("SELECT id FROM movies WHERE id=?", (payload.movie_id,)) is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Movie not found")
        with db.transaction() as connection:
            connection.execute(
                """INSERT INTO ratings(user_id,movie_id,rating) VALUES(?,?,?)
                   ON CONFLICT(user_id,movie_id) DO UPDATE SET rating=excluded.rating, created_at=CURRENT_TIMESTAMP""",
                (user["id"], payload.movie_id, payload.rating),
            )
            refresh_onboarding(connection, user["id"])
        return {"ok": True}

    @app.post("/rooms", status_code=201)
    def create_room(user=Depends(current_user)):
        code = new_room_code()
        with db.transaction() as connection:
            cursor = connection.execute("INSERT INTO rooms(code,owner_id) VALUES(?,?)", (code, user["id"]))
            room_id = int(cursor.lastrowid)
            connection.execute("INSERT INTO room_members(room_id,user_id) VALUES(?,?)", (room_id, user["id"]))
            connection.execute("INSERT INTO constraints_config(room_id) VALUES(?)", (room_id,))
        return {"id": room_id, "code": code, "owner_id": user["id"]}

    @app.post("/rooms/{code}/join")
    def join_room(code: str, user=Depends(current_user)):
        room = db.query_one("SELECT * FROM rooms WHERE code=?", (code.upper(),))
        if room is None or room["status"] != "open":
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Open room not found")
        count = db.query_one("SELECT COUNT(*) count FROM room_members WHERE room_id=?", (room["id"],))["count"]
        if int(count) >= 5:
            raise HTTPException(status.HTTP_409_CONFLICT, "Room already has 5 members")
        with db.transaction() as connection:
            connection.execute("INSERT OR IGNORE INTO room_members(room_id,user_id) VALUES(?,?)", (room["id"], user["id"]))
        return {"id": room["id"], "code": room["code"]}

    @app.get("/rooms/{code}")
    def room_detail(code: str, user=Depends(current_user)):
        room = db.query_one("SELECT * FROM rooms WHERE code=?", (code.upper(),))
        if room is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Room not found")
        require_member(room["id"], user["id"])
        members = db.query_all(
            """SELECT users.id,users.username,users.onboarding_complete,room_members.ready
               FROM room_members JOIN users ON users.id=room_members.user_id
               WHERE room_members.room_id=? ORDER BY room_members.joined_at""", (room["id"],),
        )
        constraints = db.query_one("SELECT * FROM constraints_config WHERE room_id=?", (room["id"],))
        return {
            "id": room["id"], "code": room["code"], "owner_id": room["owner_id"], "status": room["status"],
            "members": [{"id": row["id"], "username": row["username"], "ready": bool(row["ready"]), "onboarding_complete": bool(row["onboarding_complete"])} for row in members],
            "constraints": {
                "preferred_genres": json_list(constraints["preferred_genres_json"]),
                "excluded_genres": json_list(constraints["excluded_genres_json"]),
                "max_runtime": constraints["max_runtime"],
                "excluded_movie_ids": json_list(constraints["excluded_movie_ids_json"]),
            },
        }

    @app.post("/rooms/{room_id}/ready")
    def toggle_ready(room_id: int, user=Depends(current_user)):
        member = require_member(room_id, user["id"])
        value = 0 if member["ready"] else 1
        with db.transaction() as connection:
            connection.execute("UPDATE room_members SET ready=? WHERE room_id=? AND user_id=?", (value, room_id, user["id"]))
        return {"ready": bool(value)}

    @app.put("/rooms/{room_id}/constraints")
    def update_constraints(room_id: int, payload: ConstraintRequest, user=Depends(current_user)):
        room = room_by_id(room_id)
        if room["owner_id"] != user["id"]:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the room owner can update constraints")
        overlap = {value.lower() for value in payload.preferred_genres} & {value.lower() for value in payload.excluded_genres}
        if overlap:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Genre cannot be preferred and excluded: {sorted(overlap)}")
        with db.transaction() as connection:
            connection.execute(
                """UPDATE constraints_config SET preferred_genres_json=?,excluded_genres_json=?,
                   max_runtime=?,excluded_movie_ids_json=? WHERE room_id=?""",
                (json.dumps(payload.preferred_genres), json.dumps(payload.excluded_genres), payload.max_runtime, json.dumps(payload.excluded_movie_ids), room_id),
            )
        return {"ok": True}

    @app.post("/rooms/{room_id}/recommend", status_code=201)
    def recommend(room_id: int, payload: RecommendRequest, user=Depends(current_user)):
        room = room_by_id(room_id)
        if room["owner_id"] != user["id"]:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the room owner can start recommendations")
        members = db.query_all(
            """SELECT users.id,users.onboarding_complete,room_members.ready FROM room_members
               JOIN users ON users.id=room_members.user_id WHERE room_id=?""", (room_id,),
        )
        if not 2 <= len(members) <= 5:
            raise HTTPException(status.HTTP_409_CONFLICT, "Room must contain 2-5 members")
        if not all(row["onboarding_complete"] and row["ready"] for row in members):
            raise HTTPException(status.HTTP_409_CONFLICT, "Every member must finish onboarding and be ready")
        constraints = db.query_one("SELECT * FROM constraints_config WHERE room_id=?", (room_id,))
        try:
            result, model_version = build_recommendations(
                db, [int(row["id"]) for row in members], constraints,
                payload.strategy, payload.threshold, payload.top_k,
            )
        except ValueError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
        if not result.items:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "; ".join(result.warnings))
        deadline = datetime.now(UTC) + timedelta(seconds=60)
        with db.transaction() as connection:
            cursor = connection.execute(
                """INSERT INTO recommendation_runs(room_id,model_version,strategy,threshold,voting_deadline)
                   VALUES(?,?,?,?,?)""",
                (room_id, model_version, result.strategy, result.threshold, deadline.isoformat()),
            )
            run_id = int(cursor.lastrowid)
            for item in result.items:
                connection.execute(
                    """INSERT INTO recommendation_items
                       (run_id,movie_id,rank,group_score,minimum_score,disagreement,member_scores_json,reasons_json)
                       VALUES(?,?,?,?,?,?,?,?)""",
                    (run_id, item.movie_id, item.rank, item.group_score, item.minimum_score,
                     item.disagreement, json.dumps(item.member_scores), json.dumps(item.reasons, ensure_ascii=False)),
                )
        return {"run_id": run_id, "model_version": model_version, "strategy": result.strategy, "voting_deadline": deadline.isoformat()}

    @app.get("/runs/{run_id}/items")
    def run_items(run_id: int, user=Depends(current_user)):
        run = db.query_one("SELECT * FROM recommendation_runs WHERE id=?", (run_id,))
        if run is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
        require_member(run["room_id"], user["id"])
        rows = db.query_all(
            """SELECT recommendation_items.*,movies.title,movies.genres_json,movies.runtime,movies.poster_url
               FROM recommendation_items JOIN movies ON movies.id=recommendation_items.movie_id
               WHERE run_id=? ORDER BY rank""", (run_id,),
        )
        return {
            "run_id": run_id, "model_version": run["model_version"], "strategy": run["strategy"],
            "threshold": run["threshold"], "voting_deadline": run["voting_deadline"],
            "items": [
                {
                    "movie_id": row["movie_id"], "title": row["title"], "rank": row["rank"],
                    "genres": json_list(row["genres_json"]), "runtime": row["runtime"], "poster_url": row["poster_url"],
                    "group_score": row["group_score"], "minimum_score": row["minimum_score"],
                    "disagreement": row["disagreement"], "member_scores": json_list(row["member_scores_json"]),
                    "reasons": json_list(row["reasons_json"]),
                }
                for row in rows
            ],
        }

    @app.post("/runs/{run_id}/votes")
    def vote(run_id: int, payload: VoteRequest, user=Depends(current_user)):
        run = db.query_one("SELECT * FROM recommendation_runs WHERE id=?", (run_id,))
        if run is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
        require_member(run["room_id"], user["id"])
        if run["status"] == "complete" or (
            run["voting_deadline"] and datetime.fromisoformat(run["voting_deadline"]) <= datetime.now(UTC)
        ):
            raise HTTPException(status.HTTP_409_CONFLICT, "Voting has closed")
        if db.query_one("SELECT movie_id FROM recommendation_items WHERE run_id=? AND movie_id=?", (run_id, payload.movie_id)) is None:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Vote must target a shortlisted movie")
        with db.transaction() as connection:
            connection.execute(
                """INSERT INTO votes(run_id,user_id,movie_id) VALUES(?,?,?)
                   ON CONFLICT(run_id,user_id) DO UPDATE SET movie_id=excluded.movie_id,created_at=CURRENT_TIMESTAMP""",
                (run_id, user["id"], payload.movie_id),
            )
        return {"ok": True}

    @app.get("/runs/{run_id}/result")
    def result(run_id: int, user=Depends(current_user)):
        run = db.query_one("SELECT * FROM recommendation_runs WHERE id=?", (run_id,))
        if run is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
        require_member(run["room_id"], user["id"])
        rows = db.query_all(
            """SELECT recommendation_items.movie_id,movies.title,recommendation_items.group_score,
                      recommendation_items.minimum_score,COUNT(votes.user_id) vote_count
               FROM recommendation_items JOIN movies ON movies.id=recommendation_items.movie_id
               LEFT JOIN votes ON votes.run_id=recommendation_items.run_id AND votes.movie_id=recommendation_items.movie_id
               WHERE recommendation_items.run_id=? GROUP BY recommendation_items.movie_id
               ORDER BY vote_count DESC,group_score DESC,minimum_score DESC,recommendation_items.movie_id ASC""", (run_id,),
        )
        member_count = int(db.query_one("SELECT COUNT(*) count FROM room_members WHERE room_id=?", (run["room_id"],))["count"])
        vote_count = int(db.query_one("SELECT COUNT(*) count FROM votes WHERE run_id=?", (run_id,))["count"])
        winner = dict(rows[0]) if rows and vote_count else None
        deadline_passed = bool(
            run["voting_deadline"] and datetime.fromisoformat(run["voting_deadline"]) <= datetime.now(UTC)
        )
        complete = vote_count >= member_count or deadline_passed
        if complete and winner and run["status"] != "complete":
            with db.transaction() as connection:
                connection.execute("UPDATE recommendation_runs SET status='complete',winner_movie_id=? WHERE id=?", (winner["movie_id"], run_id))
        return {
            "status": "complete" if complete else "voting", "votes_cast": vote_count,
            "member_count": member_count, "winner": winner,
            "tally": [dict(row) for row in rows], "voting_deadline": run["voting_deadline"],
            "deadline_passed": deadline_passed,
        }

    return app


app = create_app()
