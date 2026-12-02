from __future__ import annotations

import os

from app import paths


def test_data_path_stays_under_writable_data_root(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "DATA_DIR", str(tmp_path))
    assert paths.data_path("projects", "model.pt") == os.path.join(str(tmp_path), "projects", "model.pt")


def test_shared_path_can_point_to_installed_read_only_assets(tmp_path, monkeypatch):
    monkeypatch.setenv("CNNBUDDY_SHARED_DIR", str(tmp_path))
    assert paths.shared_path("dataset_meta.json") == os.path.join(str(tmp_path), "dataset_meta.json")
