"""Ingest into a real (throwaway) database. A stand-in embedder keeps these tests fast and offline."""
import numpy as np
import pytest

from rag import embedding
from rag.ingest import ingest


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "a.txt").write_text("The pier opened in 1902.")
    (tmp_path / "b.md").write_text("# Ferries\n\nFerries leave hourly.")
    return tmp_path


def contents(con) -> list[str]:
    return [c for (c,) in con.execute("SELECT content FROM chunks JOIN documents d ON d.id = document_id "
                                      "ORDER BY d.path, chunk_index")]


def test_second_run_embeds_nothing(con, folder, embedded):
    assert len(ingest(con, folder).saved) == 2
    assert contents(con) == ["The pier opened in 1902.", "Ferries\n\nFerries leave hourly."]
    embedded.clear()
    again = ingest(con, folder)
    assert (len(again.unchanged), again.saved, embedded) == (2, [], [])


def test_changed_file_is_replaced(con, folder, embedded):
    ingest(con, folder)
    (folder / "a.txt").write_text("The pier opened in 1903.")
    embedded.clear()
    ingest(con, folder)
    assert embedded == ["The pier opened in 1903."]
    assert contents(con)[0] == "The pier opened in 1903." and len(contents(con)) == 2


def test_deleted_file_is_forgotten_but_other_folders_are_kept(con, tmp_path, embedded):
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.txt").write_text(f"Folder {name}.")
        ingest(con, tmp_path / name)
    (tmp_path / "one" / "a.txt").unlink()
    assert len(ingest(con, tmp_path / "one").removed) == 1
    assert contents(con) == ["Folder two."]


def test_broken_file_keeps_its_old_version_and_does_not_stop_the_rest(con, folder, embedded):
    ingest(con, folder)
    (folder / "a.txt").write_text("")
    (folder / "c.txt").write_text("New file.")
    result = ingest(con, folder)
    assert len(result.failed) == 1 and len(result.saved) == 1
    assert contents(con) == ["The pier opened in 1902.", "Ferries\n\nFerries leave hourly.", "New file."]


@pytest.mark.parametrize("change", ["overlap", "model", "force"])
def test_new_settings_or_force_re_embed_everything(con, folder, embedded, monkeypatch, change):
    ingest(con, folder)
    if change == "overlap":
        monkeypatch.setenv("CHUNK_OVERLAP", "10")
    if change == "model":
        monkeypatch.setattr(embedding, "MODEL", "another-model")
    assert len(ingest(con, folder, force=change == "force").saved) == 2


def test_real_model_puts_the_right_passage_first():
    if not (embedding.ROOT / ".cache" / "fastembed").exists():
        pytest.skip("the embedding model has not been downloaded")
    passages = embedding.embed_passages(["Ferries leave every 40 minutes.", "The lighthouse is 31 metres tall."])
    scores = np.array(passages) @ embedding.embed_query("What is the height of the lighthouse?")
    assert np.allclose(np.linalg.norm(passages, axis=1), 1, atol=1e-3)
    assert scores.argmax() == 1
