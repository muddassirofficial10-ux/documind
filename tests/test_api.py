import pytest
from fastapi.testclient import TestClient

from documind import api
from documind.limits import RateLimiter


@pytest.fixture
def client(tmp_path, monkeypatch, embedder, llm):
    # Swap in a temp data folder and the fake models, so tests never touch real data or Ollama.
    monkeypatch.setattr(api, "DATA_DIR", tmp_path)
    monkeypatch.setattr(api, "embedder", embedder)
    monkeypatch.setattr(api, "llm", llm)
    monkeypatch.setattr(api, "stores", {})
    monkeypatch.setattr(api, "ask_limiter", RateLimiter(1000, 60))    
    # fresh, generous limits
    monkeypatch.setattr(api, "upload_limiter", RateLimiter(1000, 60))
    return TestClient(api.app)


def upload(client, name, text, workspace="alice"):
    return client.post("/api/documents",
                       files={"file": (name, text.encode(), "text/plain")},
                       headers={"X-Workspace": workspace})


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_upload_list_ask_delete(client):
    alice = {"X-Workspace": "alice"}
    r = upload(client, "notes.txt", "The office wifi password is changed every month by the IT team.")
    assert r.status_code == 200
    assert r.json()["chunks_added"] == 1

    assert client.get("/api/documents", headers=alice).json()["documents"] == ["notes.txt"]

    r = client.post("/api/ask", headers=alice,
                    json={"question": "How often is the office wifi password changed by the IT team?"})
    assert r.status_code == 200
    assert r.json()["answer"] == "Fake answer [1]"
    assert r.json()["sources"][0]["source"] == "notes.txt"

    assert client.delete("/api/documents/notes.txt", headers=alice).status_code == 200
    assert client.get("/api/documents", headers=alice).json()["documents"] == []


def test_workspaces_are_private(client):
    upload(client, "secret.txt", "Alice's private notes", workspace="alice")
    bob = client.get("/api/documents", headers={"X-Workspace": "bob"}).json()
    assert bob["documents"] == []


def test_rejects_unsupported_file_type(client):
    assert upload(client, "photo.jpg", "not really an image").status_code == 400


def test_rejects_path_traversal_workspace(client):
    r = client.get("/api/documents", headers={"X-Workspace": "../../windows"})
    assert r.status_code == 400


def test_delete_missing_document_gives_404(client):
    assert client.delete("/api/documents/nope.txt", headers={"X-Workspace": "alice"}).status_code == 404


def test_empty_question_is_rejected(client):
    r = client.post("/api/ask", json={"question": ""}, headers={"X-Workspace": "alice"})
    assert r.status_code == 422


def test_too_many_questions_get_429(client, monkeypatch):
    monkeypatch.setattr(api, "ask_limiter", RateLimiter(2, 60))
    alice = {"X-Workspace": "alice"}
    codes = [client.post("/api/ask", json={"question": "hi"}, headers=alice).status_code
             for _ in range(3)]
    assert codes == [200, 200, 429]


def test_document_limit_per_workspace(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_DOCUMENTS", 1)
    assert upload(client, "one.txt", "first file").status_code == 200
    assert upload(client, "two.txt", "second file").status_code == 400


def test_ai_service_down_gives_503(client, monkeypatch):
    class BrokenLLM:
        def chat(self, system, user):
            raise RuntimeError("GROQ_API_KEY is not set")
    monkeypatch.setattr(api, "llm", BrokenLLM())
    upload(client, "notes.txt", "The office wifi password is changed every month by the IT team.")
    r = client.post("/api/ask", headers={"X-Workspace": "alice"},
                    json={"question": "How often is the office wifi password changed by the IT team?"})
    assert r.status_code == 503
