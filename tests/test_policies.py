"""Unit tests for policies.py isolated storage."""
import policies as store


def test_policy_storage_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA", tmp_path)
    monkeypatch.setattr(store, "POLICIES_FILE", tmp_path / "policies.json")

    assert store.load_all() == {}

    (tmp_path / "policies.json").write_text("{corrupt", encoding="utf-8")
    assert store.load_all() == {}

    all_pols = {}
    p1 = store.create(all_pols, name="Policy One", filename="one.pdf", pages=3, chunks=5)
    p2 = store.create(all_pols, name="Policy Two", filename="two.pdf", pages=4, chunks=8)

    # Separate directories & indexes for each policy
    assert store.index_path(p1["id"]) != store.index_path(p2["id"])
    assert store.files_dir(p1["id"]) != store.files_dir(p2["id"])

    all_pols[p1["id"]]["created"] = "2026-01-01T00:00:00"
    all_pols[p2["id"]]["created"] = "2026-02-01T00:00:00"
    store.save_all(all_pols)

    loaded = store.load_all()
    assert [p["id"] for p in store.recent_first(loaded)] == [p2["id"], p1["id"]]

    assert store.delete(loaded, p1["id"]) is True
    assert store.delete(loaded, "missing") is False
    assert p1["id"] not in store.load_all()
    assert not store.policy_dir(p1["id"]).exists()
