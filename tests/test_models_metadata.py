from app.database.models import Base, DocumentChunk


def test_tables_and_tenant_isolation_registered():
    tables = set(Base.metadata.tables.keys())
    expected = {
        "users",
        "sessions",
        "conversations",
        "messages",
        "execution_logs",
        "documents",
        "document_chunks",
    }
    assert expected.issubset(tables)
    assert "tenant_id" in DocumentChunk.__table__.columns
