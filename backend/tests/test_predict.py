"""Tests for batch prediction ("use my model") — pure logic, no PyTorch needed."""
import io
import json
import os
import zipfile

import pytest

from app import predict
from app.predict import (
    PredictJobStore,
    build_csv,
    collect_images,
    copy_into_folders,
    extract_zip_safely,
    needs_review,
    safe_folder_name,
    summarise,
    unique_path,
)


def _rows():
    return [
        {"file": "a.jpg", "top": [{"name": "cat", "percent": 91.4}, {"name": "dog", "percent": 6.1}, {"name": "fox", "percent": 1.0}], "error": ""},
        {"file": "b.jpg", "top": [{"name": "dog", "percent": 55.0}, {"name": "cat", "percent": 40.0}, {"name": "fox", "percent": 5.0}], "error": ""},
        {"file": "sub/c.png", "top": [{"name": "cat/dog", "percent": 80.0}], "error": ""},
        {"file": "broken.bmp", "top": [], "error": "Could not read this picture (OSError)."},
    ]


def test_safe_folder_names_survive_odd_labels(tmp_path):
    assert safe_folder_name("cat/dog: *?") == "cat_dog"
    assert safe_folder_name("  T-shirt/top  ") == "T-shirt_top"
    assert safe_folder_name("...") == "unlabelled"
    assert safe_folder_name("") == "unlabelled"
    assert safe_folder_name("a" * 200) == "a" * 80
    # a folder with that name can actually be created
    os.mkdir(tmp_path / safe_folder_name("cat/dog: *?"))
    assert safe_folder_name("cat   dog") == "cat dog"


def test_unique_path_never_overwrites(tmp_path):
    first = unique_path(str(tmp_path), "photo.jpg")
    with open(first, "w") as stream:
        stream.write("one")
    second = unique_path(str(tmp_path), "photo.jpg")
    assert second.endswith("photo-1.jpg")
    with open(second, "w") as stream:
        stream.write("two")
    assert unique_path(str(tmp_path), "photo.jpg").endswith("photo-2.jpg")
    assert open(first).read() == "one"


def test_collect_images_is_sorted_limited_and_skips_other_files(tmp_path):
    (tmp_path / "nested").mkdir()
    for name in ("b.png", "a.jpg", "notes.txt", "model.pt"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "nested" / "c.jpeg").write_bytes(b"x")
    found, over = collect_images(str(tmp_path))
    assert found == ["a.jpg", "b.png", "nested/c.jpeg"]
    assert over == 0

    limited, overflow = collect_images(str(tmp_path), limit=2)
    assert limited == ["a.jpg", "b.png"]
    assert overflow == 1

    try:
        os.symlink(tmp_path / "a.jpg", tmp_path / "link.png")
    except (OSError, NotImplementedError):
        pass
    else:
        assert "link.png" not in collect_images(str(tmp_path))[0]


def test_zip_extraction_skips_junk_and_refuses_path_escape(tmp_path):
    archive_path = tmp_path / "photos.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("cats/one.jpg", b"1")
        archive.writestr("dogs/two.png", b"22")
        archive.writestr("readme.txt", b"not a picture")
        archive.writestr("outer/nested/three.bmp", b"333")
    dest = tmp_path / "out"
    result = extract_zip_safely(str(archive_path), str(dest))
    assert result["extracted"] == 3
    assert result["skippedNotImage"] == 1
    found, _ = collect_images(str(dest))
    assert found == ["cats/one.jpg", "dogs/two.png", "outer/nested/three.bmp"]

    # A "../../" entry must stay contained inside the job folder, never escape it.
    escape = tmp_path / "evil.zip"
    with zipfile.ZipFile(escape, "w") as archive:
        archive.writestr("../../outside.png", b"nope")
        archive.writestr("/etc/absolute.png", b"nope")
    contained = tmp_path / "out2"
    result = extract_zip_safely(str(escape), str(contained))
    assert result["extracted"] == 2
    assert (contained / "outside.png").is_file()
    assert (contained / "etc" / "absolute.png").is_file()
    assert not (tmp_path.parent / "outside.png").exists()
    assert not (tmp_path / "outside.png").exists()
    assert not os.path.exists("/etc/absolute.png")


def test_zip_extraction_enforces_size_and_count_limits(tmp_path, monkeypatch):
    archive_path = tmp_path / "many.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for index in range(4):
            archive.writestr(f"img{index}.png", b"x" * 10)
    monkeypatch.setattr(predict, "MAX_IMAGES_PER_JOB", 3)
    with pytest.raises(ValueError, match="limited to 3"):
        extract_zip_safely(str(archive_path), str(tmp_path / "out"))

    monkeypatch.setattr(predict, "MAX_IMAGES_PER_JOB", 5_000)
    monkeypatch.setattr(predict, "MAX_UPLOAD_BYTES", 25)
    with pytest.raises(ValueError, match="MB of pictures"):
        extract_zip_safely(str(archive_path), str(tmp_path / "out2"))

    monkeypatch.setattr(predict, "MAX_UPLOAD_BYTES", 1024 * 1024 * 1024)
    monkeypatch.setattr(predict, "MAX_IMAGE_BYTES", 5)
    result = extract_zip_safely(str(archive_path), str(tmp_path / "out3"))
    assert result["extracted"] == 0
    assert result["skippedOversize"] == 4


def test_csv_has_a_review_column_and_honest_blanks():
    text = build_csv(_rows(), 70)
    lines = text.strip().split("\n")
    assert lines[0] == "file,predicted,confidence_percent,second_guess,second_percent,third_guess,third_percent,needs_review"
    assert lines[1].startswith("a.jpg,cat,91.4,dog,6.1,fox,1.0,no")
    assert lines[2].startswith("b.jpg,dog,55.0,cat,40.0,fox,5.0,yes")   # below the 70% threshold
    assert lines[3] == "sub/c.png,cat/dog,80.0,,,,,no"                   # only one guess available
    assert lines[4].startswith("broken.bmp,,,,,,,yes")                  # unreadable → review, no fake answer
    assert needs_review(69.9, 70) is True and needs_review(70.0, 70) is False


def test_summary_counts_labels_and_review_pile():
    summary = summarise(_rows(), 70)
    assert summary["total"] == 4
    assert summary["predicted"] == 3
    assert summary["unreadable"] == 1
    assert summary["needsReview"] == 2          # b.jpg (55%) + broken.bmp
    assert summary["averageConfidencePercent"] == pytest.approx(75.5, abs=0.1)
    assert summary["perLabel"][0] == {"name": "cat", "count": 1}
    assert {item["name"] for item in summary["perLabel"]} == {"cat", "dog", "cat/dog"}
    assert summary["thresholdPercent"] == 70.0


def test_copy_into_folders_copies_without_touching_originals(tmp_path):
    source = tmp_path / "images"
    (source / "sub").mkdir(parents=True)
    (source / "a.jpg").write_bytes(b"aaa")
    (source / "b.jpg").write_bytes(b"bbb")
    (source / "c.png").write_bytes(b"ccc")
    (source / "broken.bmp").write_bytes(b"ddd")
    rows = _rows()
    rows[2]["file"] = "c.png"
    rows.append({"file": "ghost.jpg", "top": [{"name": "cat", "percent": 99.0}], "error": ""})

    output = tmp_path / "sorted"
    result = copy_into_folders(rows, str(source), str(output), 70)
    assert result["copied"] == 4
    assert result["missing"] == 1                       # ghost.jpg is not in the job
    assert result["needsReview"] == 2                   # b.jpg (55%) + broken.bmp
    assert (output / "cat" / "a.jpg").read_bytes() == b"aaa"
    assert (output / "cat_dog" / "c.png").read_bytes() == b"ccc"
    assert (output / predict.REVIEW_FOLDER / "b.jpg").read_bytes() == b"bbb"
    assert (output / predict.REVIEW_FOLDER / "broken.bmp").read_bytes() == b"ddd"
    # originals untouched
    assert sorted(os.listdir(source)) == ["a.jpg", "b.jpg", "broken.bmp", "c.png", "sub"]
    assert "Originals were left exactly where they were" in result["note"]

    # re-sorting replaces CNNbuddy's own sorted folder, never duplicating files
    again = copy_into_folders(rows, str(source), str(output), 70)
    assert again["copied"] == 4
    assert sorted(name for name in os.listdir(output / "cat")) == ["a.jpg"]

    with pytest.raises(ValueError, match="own folder"):
        copy_into_folders(rows, str(source), str(source), 70)


def test_copy_into_folders_refuses_to_fill_the_disk(tmp_path, monkeypatch):
    source = tmp_path / "images"
    source.mkdir()
    (source / "big.jpg").write_bytes(b"x" * 500)
    monkeypatch.setattr(predict, "MAX_SORTED_BYTES", 100)
    with pytest.raises(ValueError, match="safety limit"):
        copy_into_folders([{"file": "big.jpg", "top": [{"name": "cat", "percent": 99}], "error": ""}],
                          str(source), str(tmp_path / "sorted"), 70)


def test_label_with_a_slash_becomes_a_safe_folder(tmp_path):
    source = tmp_path / "images"
    source.mkdir()
    (source / "a.jpg").write_bytes(b"aaa")
    output = tmp_path / "sorted"
    result = copy_into_folders(
        [{"file": "a.jpg", "top": [{"name": "cat/dog", "percent": 99}], "error": ""}],
        str(source), str(output), 70)
    assert result["folders"] == [{"name": "cat_dog", "count": 1}]
    assert (output / "cat_dog" / "a.jpg").is_file()


def test_job_store_lifecycle_and_upload_counting(tmp_path):
    store = PredictJobStore(str(tmp_path / "predict"))
    job = store.create_job("My batch")
    job_id = job["id"]
    assert job["status"] == "staged"
    assert job["name"] == "My batch"

    listing = store.list_jobs()
    assert len(listing) == 1 and listing[0]["id"] == job_id and listing[0]["hasResults"] is False

    with pytest.raises(ValueError, match="does not exist"):
        store.get_meta("../escape")
    with pytest.raises(ValueError, match="does not exist"):
        store.get_meta("nope")

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zip_file:
        zip_file.writestr("one.jpg", b"1")
        zip_file.writestr("two.png", b"22")
        zip_file.writestr("skip.txt", b"text")
    archive.seek(0)
    updated = store.add_upload(job_id, "photos.zip", archive)
    assert updated["images"] == 2
    assert updated["skippedNotImage"] == 1
    assert updated["bytes"] == 3

    single = store.add_upload(job_id, "three.JPG", io.BytesIO(b"333"))
    assert single["images"] == 3

    ignored = store.add_upload(job_id, "notes.pdf", io.BytesIO(b"pdf"))
    assert ignored["images"] == 3
    assert ignored["skippedNotImage"] == 2


def test_job_store_saves_results_and_sorts_them(tmp_path):
    store = PredictJobStore(str(tmp_path / "predict"))
    job = store.create_job("Results")
    job_id = job["id"]
    images = store.images_dir(job_id)
    with open(os.path.join(images, "a.jpg"), "wb") as stream:
        stream.write(b"aaa")
    with open(os.path.join(images, "b.jpg"), "wb") as stream:
        stream.write(b"bbb")

    rows = [
        {"file": "a.jpg", "top": [{"name": "cat", "percent": 95.0}, {"name": "dog", "percent": 5.0}], "error": ""},
        {"file": "b.jpg", "top": [{"name": "dog", "percent": 30.0}, {"name": "cat", "percent": 20.0}], "error": ""},
    ]
    meta = store.save_results(job_id, rows, 70, "custom:pets")
    assert meta["status"] == "done"
    assert meta["dataset"] == "custom:pets"
    assert meta["summary"]["predicted"] == 2
    assert meta["summary"]["needsReview"] == 1
    assert store.list_jobs()[0]["hasResults"] is True

    text = open(os.path.join(store.job_dir(job_id), "results.csv"), encoding="utf-8").read()
    assert "a.jpg,cat,95.0,dog,5.0,,,no" in text
    assert "b.jpg,dog,30.0,cat,20.0,,,yes" in text

    assert store.load_rows(job_id) == rows
    result = store.sort_results(job_id)
    assert result["copied"] == 2 and result["needsReview"] == 1
    assert (tmp_path / "predict" / job_id / "sorted" / "cat" / "a.jpg").is_file()
    assert store.get_meta(job_id)["thresholdPercent"] == 70.0


def test_old_jobs_are_pruned_so_the_data_folder_cannot_grow_forever(tmp_path):
    store = PredictJobStore(str(tmp_path / "predict"))
    ids = [store.create_job(f"Job {index}")["id"] for index in range(predict.MAX_STORED_JOBS + 2)]
    remaining = [job["id"] for job in store.list_jobs()]
    assert len(remaining) == predict.MAX_STORED_JOBS
    assert ids[-1] in remaining and ids[0] not in remaining
    for job_id in ids:
        assert os.path.isdir(store.job_dir(job_id)) == (job_id in remaining)


def test_delete_job_removes_only_that_job(tmp_path):
    store = PredictJobStore(str(tmp_path / "predict"))
    first = store.create_job("One")["id"]
    second = store.create_job("Two")["id"]
    store.delete_job(first)
    assert [job["id"] for job in store.list_jobs()] == [second]
    with pytest.raises(ValueError, match="does not exist"):
        store.delete_job(first)


def test_results_are_json_round_trippable(tmp_path):
    store = PredictJobStore(str(tmp_path / "predict"))
    job_id = store.create_job("Round trip")["id"]
    rows = _rows()
    store.save_results(job_id, rows, 70, "mnist")
    assert json.loads(json.dumps(store.load_rows(job_id))) == rows


# ---------------------------------------------------------------------------
# Spreadsheet (table) jobs — same job store, different payload. Still no torch.
# ---------------------------------------------------------------------------

from app import tables as table_specs   # noqa: E402  (grouped with the table tests)

TABLE_HEADER = "age,city,spend,churned\n"
TABLE_ROWS = [
    "31,Nagpur,120.5,no\n",
    "45,Pune,10,yes\n",
    "22,Nagpur,300.25,no\n",
    "67,Mumbai,55.0,yes\n",
    "34,Pune,999.99,no\n",
    "19,Mumbai,2,yes\n",
    "50,Nagpur,480,no\n",
    "28,Pune,75.5,no\n",
    "41,Mumbai,150,yes\n",
    "36,Nagpur,20.75,no\n",
]


@pytest.fixture
def trained_table(tmp_path, monkeypatch):
    """A spreadsheet model recipe saved the way training saves it."""
    root = tmp_path / "tables"
    root.mkdir()
    monkeypatch.setattr(table_specs, "TABLE_ROOT", str(root))
    source = tmp_path / "train.csv"
    source.write_text(TABLE_HEADER + "".join(TABLE_ROWS), encoding="utf-8")
    spec = table_specs.build_spec(str(source))
    table_specs.save_spec("churn", spec)
    return spec


def new_csv_bytes(rows=TABLE_ROWS, header=TABLE_HEADER):
    return io.BytesIO((header + "".join(rows)).encode("utf-8"))


def test_table_job_is_created_without_a_picture_folder(tmp_path):
    store = PredictJobStore(root=str(tmp_path / "jobs"))
    job = store.create_job("March rows", kind="table")
    assert job["kind"] == "table"
    assert job["name"] == "March rows"
    assert job["rows"] == 0 and job["images"] == 0
    assert not os.path.isdir(store.images_dir(job["id"]))
    assert os.path.isfile(store.table_input_path(job["id"])) is False
    # unknown kinds fall back to pictures rather than guessing
    assert store.create_job("", kind="weird")["kind"] == "images"


def test_add_table_upload_stores_the_file_and_checks_it_against_the_model(tmp_path, trained_table):
    store = PredictJobStore(root=str(tmp_path / "jobs"))
    job = store.create_job(kind="table")
    meta = store.add_table_upload(job["id"], "march.csv", new_csv_bytes(), "churn")
    assert meta["tableModel"] == "churn"
    assert meta["rows"] == 10
    assert meta["task"] == "category"
    assert meta["label"] == "churned"
    assert meta["labels"] == ["no", "yes"]
    assert meta["header"] == ["age", "city", "spend", "churned"]
    assert meta["featureCount"] > 0
    assert os.path.isfile(store.table_input_path(job["id"]))
    assert store.list_jobs()[0]["kind"] == "table"


def test_add_table_upload_accepts_reordered_and_extra_columns(tmp_path, trained_table):
    store = PredictJobStore(root=str(tmp_path / "jobs"))
    job = store.create_job(kind="table")
    meta = store.add_table_upload(job["id"], "new.csv", new_csv_bytes(
        rows=["Pune,31,10,no,x\n", "Nagpur,45,20,yes,y\n"],
        header="city,age,spend,churned,invoice\n"), "churn")
    assert meta["rows"] == 2
    assert meta["extraColumns"] == ["invoice"]


def test_add_table_upload_refuses_a_missing_needed_column(tmp_path, trained_table):
    store = PredictJobStore(root=str(tmp_path / "jobs"))
    job = store.create_job(kind="table")
    with pytest.raises(ValueError, match="missing column"):
        store.add_table_upload(job["id"], "bad.csv", new_csv_bytes(header="age,churned\n", rows=["31,no\n"]), "churn")
    # the half-written file is cleaned up, and the job stays usable
    assert not os.path.isfile(store.table_input_path(job["id"]))
    assert store.get_meta(job["id"])["rows"] == 0


def test_add_table_upload_refuses_the_wrong_file_or_model(tmp_path, trained_table):
    store = PredictJobStore(root=str(tmp_path / "jobs"))
    job = store.create_job(kind="table")
    with pytest.raises(ValueError, match="needs a .csv file"):
        store.add_table_upload(job["id"], "photo.png", io.BytesIO(b"x"), "churn")
    with pytest.raises(ValueError, match="No table model recipe"):
        store.add_table_upload(job["id"], "rows.csv", new_csv_bytes(), "never-trained")
    with pytest.raises(ValueError, match="empty"):
        store.add_table_upload(job["id"], "rows.csv", io.BytesIO(b""), "churn")


def test_add_table_upload_enforces_the_size_cap(tmp_path, trained_table, monkeypatch):
    monkeypatch.setattr(predict, "MAX_TABLE_BYTES", 64)
    store = PredictJobStore(root=str(tmp_path / "jobs"))
    job = store.create_job(kind="table")
    with pytest.raises(ValueError, match=r"limited to \d+ MB"):
        store.add_table_upload(job["id"], "rows.csv", new_csv_bytes(), "churn")
    assert not os.path.isfile(store.table_input_path(job["id"]))


def test_add_table_upload_caps_the_row_count_and_says_so(tmp_path, trained_table, monkeypatch):
    monkeypatch.setattr(predict, "MAX_TABLE_ROWS_PER_JOB", 4)
    store = PredictJobStore(root=str(tmp_path / "jobs"))
    job = store.create_job(kind="table")
    meta = store.add_table_upload(job["id"], "rows.csv", new_csv_bytes(), "churn")
    assert meta["rows"] == 4
    assert meta["truncatedRows"] == 6


def test_picture_job_refuses_a_spreadsheet_upload(tmp_path, trained_table):
    store = PredictJobStore(root=str(tmp_path / "jobs"))
    pictures = store.create_job(kind="images")
    with pytest.raises(ValueError, match="holds pictures"):
        store.add_table_upload(pictures["id"], "rows.csv", new_csv_bytes(), "churn")


def test_save_table_results_records_summary_and_preview(tmp_path, trained_table):
    store = PredictJobStore(root=str(tmp_path / "jobs"))
    job = store.create_job(kind="table")
    store.add_table_upload(job["id"], "rows.csv", new_csv_bytes(), "churn")
    preview = [{"rowNumber": 1, "row": ["31", "Nagpur", "120.5", "no"],
                "values": ["no", "88.0", "yes", "12.0", "no"], "predicted": "no",
                "confidence": 88.0, "needsReview": False}]
    summary = {"task": "category", "total": 1, "predicted": 1, "unreadable": 0,
               "needsReview": 0, "thresholdPercent": 70.0,
               "perLabel": [{"label": "no", "count": 1}], "averageConfidencePercent": 88.0}
    meta = store.save_table_results(job["id"], summary, preview, 70, {"rows": 1, "review": 0, "blank": 0})
    assert meta["status"] == "done"
    assert meta["summary"]["predicted"] == 1
    assert meta["resultCounts"] == {"rows": 1, "review": 0, "blank": 0}
    assert store.load_rows(job["id"]) == preview
    assert store.list_jobs()[0]["hasResults"] is False      # no results.csv written by this call
    assert store.list_jobs()[0]["hasSorted"] is False


def test_sorting_is_refused_for_a_spreadsheet_run(tmp_path, trained_table):
    store = PredictJobStore(root=str(tmp_path / "jobs"))
    job = store.create_job(kind="table")
    store.add_table_upload(job["id"], "rows.csv", new_csv_bytes(), "churn")
    store.save_table_results(job["id"], {"total": 1}, [{"rowNumber": 1, "row": [], "values": ["no"]}], 70,
                             {"rows": 1, "review": 0, "blank": 0})
    with pytest.raises(ValueError, match="Sorting into folders is for pictures"):
        store.sort_results(job["id"])


def test_delete_removes_a_spreadsheet_run(tmp_path, trained_table):
    store = PredictJobStore(root=str(tmp_path / "jobs"))
    job = store.create_job(kind="table")
    store.add_table_upload(job["id"], "rows.csv", new_csv_bytes(), "churn")
    assert os.path.isfile(store.table_input_path(job["id"]))
    store.delete_job(job["id"])
    assert store.list_jobs() == []
    assert not os.path.isdir(os.path.join(store.root, job["id"]))
