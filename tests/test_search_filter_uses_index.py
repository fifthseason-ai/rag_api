"""A search is scoped by owner or file, and that scope must be one an index can serve."""

import pytest
from langchain_community.vectorstores.pgvector import PGVector, _get_embedding_collection_store
from sqlalchemy.dialects import postgresql

from app.routes.document_routes import _to_langchain_filter


def _where(filters):
    store = PGVector.__new__(PGVector)
    store._bind = None
    store.use_jsonb = True
    store.EmbeddingStore, _ = _get_embedding_collection_store(use_jsonb=True)
    clause = store._create_filter_clause(_to_langchain_filter(filters))
    return str(
        clause.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True})
    )


@pytest.mark.parametrize("key", ["user_id", "file_id"])
def test_one_value_reads_the_expression_the_index_covers(key):
    sql = _where({key: "kb1"})
    assert "jsonb_path_match" not in sql
    assert f"->> '{key}') IN ('kb1')" in sql


def test_a_list_and_a_missing_value_keep_their_meaning():
    assert _to_langchain_filter({"file_id": ("a", "b"), "user_id": None}) == {
        "file_id": {"$in": ["a", "b"]}
    }
