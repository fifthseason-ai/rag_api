"""The query routes embed the question off the event loop.

Embedding a new question is a blocking provider call. Made on the event loop it holds up every
other request, so simultaneous searches queue one behind another.
"""

import asyncio
import datetime
import os
from concurrent.futures import ThreadPoolExecutor

import jwt
import pytest
from fastapi.testclient import TestClient

from main import app
from app.routes import document_routes as dr

_JWT = "testsecret"

client = TestClient(app)


def _hdr():
    return {"Authorization": "Bearer " + jwt.encode(
        {"id": "u", "tid": "tA", "ent": ["kbA"], "act": ["read"],
         "exp": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1)},
        _JWT, algorithm="HS256")}


@pytest.mark.parametrize("path, body", [
    ("/query", {"query": "q", "file_id": "x", "k": 1, "entity_id": "kbA"}),
    ("/query/kbA", {"query": "q", "k": 1}),
    ("/query_multiple", {"query": "q", "file_ids": ["x"], "k": 1}),
])
def test_the_question_is_embedded_off_the_event_loop(monkeypatch, path, body):
    os.environ["JWT_SECRET"] = _JWT
    if getattr(app.state, "thread_pool", None) is None:
        app.state.thread_pool = ThreadPoolExecutor(max_workers=2)
    on_event_loop = []

    def embed(query):
        try:
            asyncio.get_running_loop()
            on_event_loop.append(True)
        except RuntimeError:
            on_event_loop.append(False)
        return [0.1, 0.2, 0.3]

    async def no_hits(*args, **kwargs):
        return []

    monkeypatch.setattr(dr, "get_cached_query_embedding", embed)
    monkeypatch.setattr(dr, "_retrieve_documents", no_hits)
    client.post(path, json=body, headers=_hdr())
    assert on_event_loop == [False]
