"""Performance history can be shared safely and never gates a simulation."""

import json
from dataclasses import replace

import pytest

from taxmodel.run import history


@pytest.fixture
def manifest():
    family = {
        "first_year": 2027,
        "last_year": 2056,
        "scenarios": 10,
        "households": 221831,
        "runs_the_gains_model": True,
        "charity_double_run": False,
        "detail": None,
        "scenarios_per_program": 5,
        "demand_bytes": 26000,
        "free_bytes": 54000,
        "compile_seconds": 121.12345,
        "execute_seconds": 33.151,
        "economy": "private",
    }
    counters = {
        "measured": True,
        "device_kind": "H100",
        "cpu_model": "CPU",
        "location": "bouchet",
        "tax_data_vintage": "old",
        "resident_bytes": 9000,
        "peak_device_bytes_in_use": 30000,
        "families": [family],
    }
    return {
        "written_at": "2026-12-18T00:00:00+00:00",
        "code_version": {"commit": "abc", "dirty": True},
        "runtime": {"jaxlib": "0.7", "jax_backend": "gpu"},
        "execution": {"counters": counters, "population_root": "/private/input"},
        "scenarios": [{"id": "private"}],
    }


def write_run(folder, manifest):
    folder.mkdir(parents=True)
    path = folder / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def test_import_is_idempotent_and_contains_only_performance_metadata(
    tmp_path, manifest
):
    path = tmp_path / "run_history.csv"
    rows = history.samples(manifest)
    history.merge(path, rows)
    original = path.read_bytes()
    assert b"private" not in original
    assert history.read_csv(path) == set(rows)
    history.merge(path, rows + rows)
    assert path.read_bytes() == original


def test_no_peak_is_attributed_to_an_arbitrary_family(manifest):
    families = manifest["execution"]["counters"]["families"]
    families.append(dict(families[0], scenarios=4))
    assert [s.peak_bytes for s in history.samples(manifest)] == [0, 0]


def test_import_skips_incomplete_and_old_runs(tmp_path, manifest):
    partial = write_run(tmp_path / "2026.partial", manifest)
    assert history.read_manifest(partial) == []
    assert history.samples({"execution": {"counters": {"measured": False}}}) == []
    del manifest["execution"]["counters"]["device_kind"]
    assert history.samples(manifest) == []


@pytest.fixture
def archive(tmp_path, monkeypatch):
    csv = tmp_path / "history.csv"
    monkeypatch.setattr(history, "HISTORY", csv)
    monkeypatch.setattr(
        history.subprocess, "check_output", lambda *a, **kw: "abc\ndef\n"
    )
    return csv


def test_recent_uses_only_compatible_samples_and_prefers_recent_commits(
    archive, manifest
):
    (row,) = history.samples(manifest)
    older = replace(row, commit="def", written_at="2027")
    history.merge(
        archive,
        [
            row,
            older,
            replace(row, commit="unrelated"),
            replace(row, device_kind="H200"),
            replace(row, jaxlib="0.6"),
            replace(row, peak_bytes=0),
            replace(row, detail=1),
            replace(row, backend="cpu"),
            replace(row, width=0),
        ],
    )
    assert history.recent("H100", "0.7", "old", None) == [row, older]


def test_new_run_is_used_immediately_and_only_once(archive, tmp_path, manifest):
    write_run(tmp_path / "2026", manifest)
    (row,) = history.samples(manifest)
    assert history.recent("H100", "0.7", "old", tmp_path) == [row]
    history.merge(archive, [row])
    assert history.recent("H100", "0.7", "old", tmp_path) == [row]


def test_missing_or_broken_history_is_harmless(archive, tmp_path, monkeypatch):
    assert history.recent("H100", "0.7", "old", tmp_path) == []
    archive.write_text("old,header\n1,2\n")
    folder = tmp_path / "2026"
    folder.mkdir()
    (folder / "manifest.json").write_text("{")
    assert history.recent("H100", "0.7", "old", tmp_path) == []

    def no_git(*args, **kwargs):
        raise OSError

    monkeypatch.setattr(history.subprocess, "check_output", no_git)
    assert history.recent("H100", "0.7", "old", tmp_path) == []


def test_vintage_is_an_exact_match_even_at_the_same_population_size(archive, manifest):
    (row,) = history.samples(manifest)
    history.merge(archive, [row])
    assert history.recent("H100", "0.7", "new", None) == []
    assert history.recent("H100", "0.7", "", None) == []
    new = replace(row, tax_data_vintage="new")
    history.merge(archive, [new])
    assert history.recent("H100", "0.7", "new", None) == [new]


def test_ill_typed_manifest_cannot_break_sizing(archive, tmp_path, manifest):
    manifest["execution"]["counters"]["families"][0]["households"] = None
    write_run(tmp_path / "2026", manifest)
    assert history.recent("H100", "0.7", "old", tmp_path) == []
