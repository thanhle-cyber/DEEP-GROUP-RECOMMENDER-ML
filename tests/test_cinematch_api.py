"""End-to-end API test for the complete CineMatch demo flow."""

from __future__ import annotations

from fastapi.testclient import TestClient
import numpy as np

from backend.app.main import DEMO_MOVIES, create_app
from cinematch.recommendation.artifacts import save_hybrid_artifact
from cinematch.recommendation.hybrid import HybridNCF
from cinematch.recommendation.metadata import catalog_from_records


def auth(client: TestClient, username: str) -> tuple[dict, dict]:
    response = client.post("/auth/register", json={"username": username, "password": "secret123"})
    assert response.status_code == 201, response.text
    payload = response.json()
    return payload, {"Authorization": f"Bearer {payload['token']}"}


def onboard(client: TestClient, headers: dict, preference: str) -> None:
    assert client.put("/users/me/preferences", headers=headers, json={"preference_text": preference}).status_code == 200
    for movie_id, rating in zip(range(1, 6), [5, 4, 2, 4, 5]):
        assert client.post("/ratings", headers=headers, json={"movie_id": movie_id, "rating": rating}).status_code == 200
    me = client.get("/me", headers=headers).json()
    assert me["onboarding_complete"] is True and me["rating_count"] == 5


def test_full_onboarding_room_recommendation_vote_flow(tmp_path):
    app = create_app(tmp_path / "cinematch-test.db")
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        owner, owner_headers = auth(client, "owner")
        member, member_headers = auth(client, "member")
        onboard(client, owner_headers, "Thích phim hành động hài, không kinh dị")
        onboard(client, member_headers, "Thích phim hài và phiêu lưu")

        room = client.post("/rooms", headers=owner_headers).json()
        joined = client.post(f"/rooms/{room['code']}/join", headers=member_headers)
        assert joined.status_code == 200
        assert client.post(f"/rooms/{room['id']}/ready", headers=owner_headers).json()["ready"] is True
        assert client.post(f"/rooms/{room['id']}/ready", headers=member_headers).json()["ready"] is True
        constraints = client.put(
            f"/rooms/{room['id']}/constraints", headers=owner_headers,
            json={"preferred_genres": ["Comedy"], "excluded_genres": ["Horror"], "max_runtime": 120, "excluded_movie_ids": []},
        )
        assert constraints.status_code == 200
        detail = client.get(f"/rooms/{room['code']}", headers=owner_headers).json()
        assert len(detail["members"]) == 2 and all(row["ready"] for row in detail["members"])

        response = client.post(
            f"/rooms/{room['id']}/recommend", headers=owner_headers,
            json={"strategy": "average_without_misery", "threshold": 2.5, "top_k": 10},
        )
        assert response.status_code == 201, response.text
        run = response.json()
        assert run["model_version"] == "demo-profile-fallback-v1"
        items = client.get(f"/runs/{run['run_id']}/items", headers=owner_headers).json()
        assert items["items"]
        assert all("Horror" not in item["genres"] for item in items["items"])
        assert all(item["member_scores"] and item["reasons"] for item in items["items"])

        first, second = items["items"][0]["movie_id"], items["items"][1]["movie_id"]
        assert client.post(f"/runs/{run['run_id']}/votes", headers=owner_headers, json={"movie_id": first}).status_code == 200
        assert client.post(f"/runs/{run['run_id']}/votes", headers=member_headers, json={"movie_id": second}).status_code == 200
        result = client.get(f"/runs/{run['run_id']}/result", headers=owner_headers).json()
        assert result["status"] == "complete"
        assert result["votes_cast"] == 2
        assert result["winner"]["movie_id"] in {first, second}


def test_owner_and_shortlist_rules_are_enforced(tmp_path):
    app = create_app(tmp_path / "rules.db")
    with TestClient(app) as client:
        _, owner_headers = auth(client, "owner2")
        _, member_headers = auth(client, "member2")
        room = client.post("/rooms", headers=owner_headers).json()
        client.post(f"/rooms/{room['code']}/join", headers=member_headers)
        response = client.put(
            f"/rooms/{room['id']}/constraints", headers=member_headers,
            json={"preferred_genres": [], "excluded_genres": [], "excluded_movie_ids": []},
        )
        assert response.status_code == 403
        response = client.post(
            f"/rooms/{room['id']}/recommend", headers=owner_headers,
            json={"strategy": "average", "threshold": 2.5, "top_k": 10},
        )
        assert response.status_code == 409


def test_backend_can_serve_a_versioned_hybrid_artifact(tmp_path, monkeypatch):
    genre_names = sorted({genre for _, _, genres, *_ in DEMO_MOVIES for genre in genres})
    lookup = {name: index for index, name in enumerate(genre_names)}
    genres = np.zeros((len(DEMO_MOVIES), len(genre_names)), dtype=np.float32)
    for row, (_, _, values, *_rest) in enumerate(DEMO_MOVIES):
        for value in values:
            genres[row, lookup[value]] = 1
    catalog = catalog_from_records(
        [row[0] for row in DEMO_MOVIES], [row[1] for row in DEMO_MOVIES], genres,
        runtimes=[row[4] for row in DEMO_MOVIES], overviews=[row[5] for row in DEMO_MOVIES],
        genre_names=genre_names,
    )
    metadata = catalog.metadata_matrix
    model = HybridNCF(1, catalog.n_items, metadata.shape[1], metadata.shape[1], 8, factors=4, feature_dim=4, layers=[8])
    artifact = save_hybrid_artifact(
        tmp_path / "hybrid_api_v1.pt", model, catalog, np.asarray([1]),
        np.zeros((1, metadata.shape[1]), dtype=np.float32), np.zeros((1, 8), dtype=np.float32),
        np.zeros((catalog.n_items, 8), dtype=np.float32), "hashing-test-fallback", "api-test-v1",
    )
    monkeypatch.setenv("CINEMATCH_ARTIFACT", str(artifact))
    app = create_app(tmp_path / "artifact-api.db")
    with TestClient(app) as client:
        _, owner_headers = auth(client, "artifact_owner")
        _, member_headers = auth(client, "artifact_member")
        onboard(client, owner_headers, "Thích hành động hài")
        onboard(client, member_headers, "Thích phiêu lưu")
        room = client.post("/rooms", headers=owner_headers).json()
        client.post(f"/rooms/{room['code']}/join", headers=member_headers)
        client.post(f"/rooms/{room['id']}/ready", headers=owner_headers)
        client.post(f"/rooms/{room['id']}/ready", headers=member_headers)
        response = client.post(
            f"/rooms/{room['id']}/recommend", headers=owner_headers,
            json={"strategy": "average", "threshold": 2.5, "top_k": 5},
        )
        assert response.status_code == 201, response.text
        assert response.json()["model_version"] == "hybrid_api_v1"
