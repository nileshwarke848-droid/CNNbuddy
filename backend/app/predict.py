"""Batch prediction — put a trained CNN to work on the user's own picture files.

Plain English: after training, you point the model at a folder or ZIP of
unlabelled pictures and get a spreadsheet back — file name, best guess, how
confident it is, and its next two guesses. Optionally CNNbuddy then **copies**
(never moves) those pictures into one folder per guessed label, with a separate
"needs review" folder for the ones it was unsure about.

Honest scope: image models trained on this PC only, using the weights from the
most recent training run. Nothing is uploaded anywhere; files stay inside
CNNbuddy's local data folder until the job is deleted. It cannot predict from
CSV/table models, cannot read text inside pictures (no OCR), and confidence is
the model's own opinion — not a guarantee.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import tempfile
import time
import uuid
import zipfile
from typing import Any, Iterable, Iterator

from .paths import data_path

PREDICT_ROOT = data_path("predict")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

MAX_IMAGES_PER_JOB = 5_000
MAX_UPLOAD_BYTES = 1024 * 1024 * 1024      # 1 GiB of pictures per job
MAX_IMAGE_BYTES = 25 * 1024 * 1024         # 25 MiB per single picture
MAX_SORTED_BYTES = 2 * 1024 * 1024 * 1024  # copying must not silently fill the disk
MAX_STORED_JOBS = 5
MAX_PREVIEW_ROWS = 40
REVIEW_FOLDER = "_needs review"

CSV_COLUMNS = [
    "file", "predicted", "confidence_percent",
    "second_guess", "second_percent",
    "third_guess", "third_percent",
    "needs_review",
]

_JOB_ID = re.compile(r"[0-9a-f]{12}")


# ---------------------------------------------------------------------------
# Pure helpers (no PyTorch) — these are unit-tested without the AI engine.
# ---------------------------------------------------------------------------

def is_image_name(name: str) -> bool:
    return str(name or "").lower().endswith(IMG_EXTS)


def safe_folder_name(label: str) -> str:
    """Turn a predicted label into a folder name that is safe on Windows/macOS/Linux."""
    cleaned = re.sub(r"[\\/:*?\"<>|\x00-\x1f]", "_", str(label or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip(" ._")[:80].strip(" ._")
    return cleaned or "unlabelled"


def unique_path(directory: str, filename: str) -> str:
    """Return a path inside `directory` that does not overwrite an existing file."""
    base, ext = os.path.splitext(filename)
    candidate = os.path.join(directory, filename)
    counter = 1
    while os.path.exists(candidate):
        candidate = os.path.join(directory, f"{base}-{counter}{ext}")
        counter += 1
    return candidate


def collect_images(root: str, limit: int = MAX_IMAGES_PER_JOB) -> tuple[list[str], int]:
    """List image files under `root` as relative paths, sorted; also report how many were over the limit."""
    found: list[str] = []
    if not os.path.isdir(root):
        return [], 0
    for folder, _dirs, files in os.walk(root):
        for name in files:
            if not is_image_name(name):
                continue
            full = os.path.join(folder, name)
            if os.path.islink(full):
                continue
            relative = os.path.relpath(full, root).replace(os.sep, "/")
            found.append(relative)
    found.sort()
    return found[:limit], max(0, len(found) - limit)


def extract_zip_safely(zip_path: str, dest: str) -> dict[str, Any]:
    """Unpack only image entries, refusing path escapes, oversized files and bombs."""
    os.makedirs(dest, exist_ok=True)
    dest_abs = os.path.abspath(dest)
    extracted = 0
    skipped_not_image = 0
    skipped_oversize = 0
    total_bytes = 0
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            if not is_image_name(name):
                skipped_not_image += 1
                continue
            parts = [part for part in name.split("/") if part not in ("", ".", "..")]
            if not parts:
                skipped_not_image += 1
                continue
            target = os.path.abspath(os.path.join(dest, *parts))
            if not target.startswith(dest_abs + os.sep):
                raise ValueError("That ZIP contains an unsafe path; nothing was extracted from it.")
            if info.file_size > MAX_IMAGE_BYTES:
                skipped_oversize += 1
                continue
            if total_bytes + info.file_size > MAX_UPLOAD_BYTES:
                raise ValueError(f"A job is limited to {MAX_UPLOAD_BYTES // (1024 * 1024)} MB of pictures. Split the folder into smaller jobs.")
            if extracted >= MAX_IMAGES_PER_JOB:
                raise ValueError(f"A job is limited to {MAX_IMAGES_PER_JOB:,} pictures. Split the folder into smaller jobs.")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with archive.open(info) as source, open(target, "wb") as out:
                shutil.copyfileobj(source, out, 1024 * 256)
            total_bytes += info.file_size
            extracted += 1
    return {"extracted": extracted, "skippedNotImage": skipped_not_image,
            "skippedOversize": skipped_oversize, "bytes": total_bytes}


def needs_review(confidence_percent: float, threshold_percent: float) -> bool:
    return float(confidence_percent) < float(threshold_percent)


def clamp_threshold(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 70.0
    if number != number:  # NaN
        return 70.0
    return min(95.0, max(0.0, number))


def build_csv(rows: Iterable[dict[str, Any]], threshold_percent: float) -> str:
    """Spreadsheet text: one line per picture, with a plain yes/no review column."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    threshold = clamp_threshold(threshold_percent)
    for row in rows:
        confidence = float(row.get("confidencePercent", 0) or 0)
        guesses = row.get("top") or []
        def pick(index: int) -> tuple[str, float]:
            if index < len(guesses):
                return str(guesses[index].get("name", "")), float(guesses[index].get("percent", 0) or 0)
            return "", 0.0
        best = pick(0)
        second = pick(1)
        third = pick(2)
        unreadable = bool(row.get("error"))
        writer.writerow([
            row.get("file", ""),
            "" if unreadable else best[0],
            "" if unreadable else f"{best[1]:.1f}",
            second[0], f"{second[1]:.1f}" if second[0] else "",
            third[0], f"{third[1]:.1f}" if third[0] else "",
            "yes" if (unreadable or needs_review(best[1], threshold)) else "no",
        ])
    return buffer.getvalue()


def summarise(rows: list[dict[str, Any]], threshold_percent: float) -> dict[str, Any]:
    """Plain-English numbers for the results screen."""
    threshold = clamp_threshold(threshold_percent)
    total = len(rows)
    readable = [row for row in rows if not row.get("error")]
    unreadable = total - len(readable)
    counts: dict[str, int] = {}
    confidence_total = 0.0
    review = 0
    for row in readable:
        top = (row.get("top") or [{}])[0]
        label = str(top.get("name", "?"))
        percent = float(top.get("percent", 0) or 0)
        counts[label] = counts.get(label, 0) + 1
        confidence_total += percent
        if needs_review(percent, threshold):
            review += 1
    return {
        "total": total,
        "predicted": len(readable),
        "unreadable": unreadable,
        "averageConfidencePercent": round(confidence_total / len(readable), 1) if readable else 0.0,
        "needsReview": review + unreadable,
        "thresholdPercent": threshold,
        "perLabel": [{"name": name, "count": count} for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))],
    }


def copy_into_folders(rows: list[dict[str, Any]], source_root: str, output_root: str, threshold_percent: float) -> dict[str, Any]:
    """Copy (never move) pictures into one folder per guessed label.

    Your originals are not touched or deleted. Files the model was unsure about
    land in a separate review folder so a person can check them.
    """
    threshold = clamp_threshold(threshold_percent)
    if os.path.abspath(output_root) == os.path.abspath(source_root):
        raise ValueError("The sorted copies need their own folder.")
    source_abs = os.path.abspath(source_root)
    total_bytes = 0
    for row in rows:
        try:
            total_bytes += os.path.getsize(os.path.join(source_abs, row["file"]))
        except OSError:
            continue
    if total_bytes > MAX_SORTED_BYTES:
        raise ValueError(f"Copying {total_bytes // (1024 * 1024)} MB of pictures would exceed the {MAX_SORTED_BYTES // (1024 * 1024 * 1024)} GB safety limit for sorted copies. Sort a smaller job, or keep just the spreadsheet.")
    shutil.rmtree(output_root, ignore_errors=True)
    os.makedirs(output_root, exist_ok=True)
    output_abs = os.path.abspath(output_root)
    copied = 0
    review = 0
    missing = 0
    per_folder: dict[str, int] = {}
    for row in rows:
        relative = str(row.get("file", ""))
        source = os.path.abspath(os.path.join(source_abs, relative))
        if not source.startswith(source_abs + os.sep) or not os.path.isfile(source):
            missing += 1
            continue
        unreadable = bool(row.get("error"))
        top = (row.get("top") or [{}])[0]
        percent = float(top.get("percent", 0) or 0)
        if unreadable or needs_review(percent, threshold):
            folder_name = REVIEW_FOLDER
            review += 1
        else:
            folder_name = safe_folder_name(top.get("name", "unlabelled"))
        folder = os.path.abspath(os.path.join(output_abs, folder_name))
        if not folder.startswith(output_abs + os.sep):
            raise ValueError("A label could not be turned into a safe folder name.")
        os.makedirs(folder, exist_ok=True)
        shutil.copy2(source, unique_path(folder, os.path.basename(relative)))
        per_folder[folder_name] = per_folder.get(folder_name, 0) + 1
        copied += 1
    return {"copied": copied, "needsReview": review, "missing": missing,
            "folders": [{"name": name, "count": count} for name, count in sorted(per_folder.items())],
            "outputFolder": output_abs,
            "note": "Originals were left exactly where they were; these are copies."}


# ---------------------------------------------------------------------------
# Job storage
# ---------------------------------------------------------------------------

class PredictJobStore:
    """Keeps each batch-prediction job in its own folder under CNNbuddy's data dir."""

    def __init__(self, root: str = PREDICT_ROOT):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)

    def _job_id(self, job_id: str) -> str:
        candidate = str(job_id or "").strip().lower()
        if not _JOB_ID.fullmatch(candidate):
            raise ValueError("That prediction job does not exist.")
        return candidate

    def job_dir(self, job_id: str) -> str:
        return os.path.join(self.root, self._job_id(job_id))

    def images_dir(self, job_id: str) -> str:
        return os.path.join(self.job_dir(job_id), "images")

    def create_job(self, name: str = "") -> dict[str, Any]:
        self._prune_old_jobs()
        job_id = uuid.uuid4().hex[:12]
        folder = os.path.join(self.root, job_id)
        os.makedirs(os.path.join(folder, "images"), exist_ok=True)
        meta = {
            "id": job_id,
            "name": str(name or "").strip()[:80] or "Untitled batch",
            "created": time.time(),
            "status": "staged",
            "images": 0,
            "overLimit": 0,
            "skippedNotImage": 0,
            "skippedOversize": 0,
            "bytes": 0,
            "dataset": "",
            "thresholdPercent": 70.0,
            "summary": None,
            "finished": None,
            "error": "",
        }
        self._write_meta(job_id, meta)
        return meta

    def _meta_path(self, job_id: str) -> str:
        return os.path.join(self.job_dir(job_id), "meta.json")

    def _write_meta(self, job_id: str, meta: dict[str, Any]) -> None:
        with open(self._meta_path(job_id), "w", encoding="utf-8") as stream:
            json.dump(meta, stream, ensure_ascii=False, indent=2)

    def get_meta(self, job_id: str) -> dict[str, Any]:
        folder = self.job_dir(job_id)
        if not os.path.isdir(folder):
            raise ValueError("That prediction job does not exist.")
        try:
            with open(self._meta_path(job_id), "r", encoding="utf-8") as stream:
                meta = json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("That job's saved details could not be read.") from exc
        if not isinstance(meta, dict):
            raise ValueError("That job's saved details are damaged.")
        return meta

    def update_meta(self, job_id: str, **changes: Any) -> dict[str, Any]:
        meta = self.get_meta(job_id)
        meta.update(changes)
        self._write_meta(job_id, meta)
        return meta

    def list_jobs(self) -> list[dict[str, Any]]:
        jobs = []
        for entry in sorted(os.listdir(self.root)):
            if not _JOB_ID.fullmatch(entry):
                continue
            try:
                meta = self.get_meta(entry)
            except ValueError:
                continue
            meta["hasResults"] = os.path.isfile(os.path.join(self.job_dir(entry), "results.csv"))
            meta["hasSorted"] = os.path.isdir(os.path.join(self.job_dir(entry), "sorted"))
            jobs.append(meta)
        jobs.sort(key=lambda item: float(item.get("created", 0)), reverse=True)
        return jobs

    def delete_job(self, job_id: str) -> None:
        folder = self.job_dir(job_id)
        if not os.path.isdir(folder):
            raise ValueError("That prediction job does not exist.")
        shutil.rmtree(folder, ignore_errors=True)

    def _prune_old_jobs(self) -> None:
        """Keep the folder from growing forever: drop the oldest finished jobs past the cap."""
        jobs = [job for job in self.list_jobs() if job.get("status") != "running"]
        while len(jobs) >= MAX_STORED_JOBS:
            oldest = jobs.pop()
            shutil.rmtree(os.path.join(self.root, oldest["id"]), ignore_errors=True)

    def add_upload(self, job_id: str, filename: str, stream) -> dict[str, Any]:
        """Save one uploaded file into the job. ZIPs are unpacked; pictures are stored as-is."""
        images = self.images_dir(job_id)
        os.makedirs(images, exist_ok=True)
        name = os.path.basename(str(filename or "").replace("\\", "/")).strip() or "upload"
        meta = self.get_meta(job_id)
        if name.lower().endswith(".zip"):
            fd, tmp = tempfile.mkstemp(prefix="predict-", suffix=".zip", dir=self.job_dir(job_id))
            total = 0
            try:
                with os.fdopen(fd, "wb") as out:
                    while True:
                        chunk = stream.read(1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > MAX_UPLOAD_BYTES:
                            raise ValueError(f"A job is limited to {MAX_UPLOAD_BYTES // (1024 * 1024)} MB of pictures.")
                        out.write(chunk)
                result = extract_zip_safely(tmp, images)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            meta["skippedNotImage"] = int(meta.get("skippedNotImage", 0)) + result["skippedNotImage"]
            meta["skippedOversize"] = int(meta.get("skippedOversize", 0)) + result["skippedOversize"]
            meta["bytes"] = int(meta.get("bytes", 0)) + result["bytes"]
        elif is_image_name(name):
            safe_name = re.sub(r"[\\/:*?\"<>|\x00-\x1f]", "_", name)[:120]
            target = unique_path(images, safe_name)
            total = 0
            with open(target, "wb") as out:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_IMAGE_BYTES:
                        out.close()
                        os.unlink(target)
                        raise ValueError(f"A single picture is limited to {MAX_IMAGE_BYTES // (1024 * 1024)} MB.")
                    if int(meta.get("bytes", 0)) + total > MAX_UPLOAD_BYTES:
                        out.close()
                        os.unlink(target)
                        raise ValueError(f"A job is limited to {MAX_UPLOAD_BYTES // (1024 * 1024)} MB of pictures.")
                    out.write(chunk)
            if total == 0:
                os.unlink(target)
                meta["skippedNotImage"] = int(meta.get("skippedNotImage", 0)) + 1
            else:
                meta["bytes"] = int(meta.get("bytes", 0)) + total
        else:
            meta["skippedNotImage"] = int(meta.get("skippedNotImage", 0)) + 1
        images_now, over_limit = collect_images(images)
        meta["images"] = len(images_now)
        meta["overLimit"] = over_limit
        self._write_meta(job_id, meta)
        return meta

    def refresh_counts(self, job_id: str) -> dict[str, Any]:
        images, over_limit = collect_images(self.images_dir(job_id))
        meta = self.get_meta(job_id)
        meta["images"] = len(images)
        meta["overLimit"] = over_limit
        self._write_meta(job_id, meta)
        return meta

    def save_results(self, job_id: str, rows: list[dict[str, Any]], threshold_percent: float, dataset: str) -> dict[str, Any]:
        threshold = clamp_threshold(threshold_percent)
        folder = self.job_dir(job_id)
        with open(os.path.join(folder, "results.csv"), "w", encoding="utf-8", newline="") as stream:
            stream.write(build_csv(rows, threshold))
        with open(os.path.join(folder, "results.json"), "w", encoding="utf-8") as stream:
            json.dump({"thresholdPercent": threshold, "rows": rows}, stream, ensure_ascii=False)
        summary = summarise(rows, threshold)
        return self.update_meta(job_id, status="done", summary=summary, dataset=dataset,
                                thresholdPercent=threshold, finished=time.time(), error="")

    def load_rows(self, job_id: str) -> list[dict[str, Any]]:
        path = os.path.join(self.job_dir(job_id), "results.json")
        if not os.path.isfile(path):
            raise ValueError("This job has no results yet. Run it first.")
        with open(path, "r", encoding="utf-8") as stream:
            data = json.load(stream)
        rows = data.get("rows") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            raise ValueError("This job's saved results are damaged.")
        return rows

    def sort_results(self, job_id: str, threshold_percent: float | None = None) -> dict[str, Any]:
        rows = self.load_rows(job_id)
        meta = self.get_meta(job_id)
        threshold = clamp_threshold(meta.get("thresholdPercent", 70.0) if threshold_percent is None else threshold_percent)
        result = copy_into_folders(rows, self.images_dir(job_id), os.path.join(self.job_dir(job_id), "sorted"), threshold)
        self.update_meta(job_id, thresholdPercent=threshold, sorted=result)
        return result


STORE = PredictJobStore()


# ---------------------------------------------------------------------------
# The PyTorch part — imported lazily so the helpers above work without it.
# ---------------------------------------------------------------------------

def _load_rows_source(root: str, relative_paths: list[str]) -> Iterator[tuple[str, Any, str]]:
    """Yield (relative_path, PIL image or None, error message)."""
    from PIL import Image, UnidentifiedImageError
    for relative in relative_paths:
        full = os.path.join(root, relative)
        try:
            image = Image.open(full)
            image.load()
            yield relative, image, ""
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            yield relative, None, f"Could not read this picture ({type(exc).__name__})."


def predict_stream(store: PredictJobStore, job_id: str, layers: list, settings: dict) -> Iterator[str]:
    """Run a batch prediction, streaming ndjson progress lines like the training run does."""
    def line(payload: dict[str, Any]) -> str:
        return json.dumps(payload, ensure_ascii=False) + "\n"

    try:
        meta = store.get_meta(job_id)
    except ValueError as exc:
        yield line({"type": "error", "message": str(exc)})
        return
    if meta.get("status") == "running":
        yield line({"type": "error", "message": "This job is already running."})
        return

    dataset = str(settings.get("dataset", "") or "").strip()
    if not dataset:
        yield line({"type": "error", "message": "Choose the dataset this model was trained on — the same picture size and labels have to be used again."})
        return
    if dataset.lower().startswith("csv:"):
        yield line({"type": "error", "message": "CSV/table models are not picture models, so batch prediction cannot use them. This screen works on image datasets (MNIST, Fashion-MNIST, CIFAR-10, or your own picture folders)."})
        return
    if not any(layer.get("type") not in {"start", "end", "note"} for layer in layers):
        yield line({"type": "error", "message": "The canvas is empty — build and train a model first, then come back here."})
        return

    images_dir = store.images_dir(job_id)
    relative_paths, over_limit = collect_images(images_dir)
    if not relative_paths:
        yield line({"type": "error", "message": "This job has no pictures in it yet. Add a folder or ZIP of pictures first."})
        return
    if over_limit:
        yield line({"type": "log", "message": f"{over_limit:,} pictures were over the {MAX_IMAGES_PER_JOB:,}-per-job limit and were left out."})

    from .train import _TRAIN_LOCK
    if not _TRAIN_LOCK.acquire(blocking=False):
        yield line({"type": "error", "message": "Training is running on this PC. Wait for it to finish — predicting at the same time would fight over the saved weights and your CPU."})
        return

    store.update_meta(job_id, status="running", images=len(relative_paths), overLimit=over_limit, error="")
    try:
        import numpy as np
        import torch
        from .model import build_model
        from .shapes import dataset_meta
        from .gradcam import _normalize, class_names
        from .paths import data_path

        try:
            batch_size = int(settings.get("batchSize", 16))
            cpu_threads = int(settings.get("cpuThreads", 2))
        except (TypeError, ValueError):
            yield line({"type": "error", "message": "Batch size and CPU threads must be numbers."})
            return
        batch_size = min(max(batch_size, 1), 64)
        cpu_threads = min(max(cpu_threads, 1), 4)
        threshold = clamp_threshold(settings.get("thresholdPercent", 70))
        torch.set_num_threads(cpu_threads)

        meta_model = dataset_meta(dataset)
        model = build_model(layers, num_classes=meta_model["num_classes"],
                            in_channels=meta_model["in_channels"], input_size=meta_model["input_size"])
        weights_path = data_path("model.pt")
        if not os.path.isfile(weights_path):
            yield line({"type": "error", "message": "No trained weights on this PC yet. Press Train in the CNN Maker first — batch prediction uses that saved model."})
            return
        try:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
        except Exception:
            yield line({"type": "error", "message": "The saved weights do not match the model on your canvas right now. Undo your last architecture change, or press Train again, then run this job."})
            return

        model.eval()
        names = class_names(dataset, meta_model["num_classes"])
        size = meta_model["input_size"]
        channels = meta_model["in_channels"]
        mean, std = _normalize(dataset)
        rows: list[dict[str, Any]] = []
        started = time.time()
        done = 0
        yield line({"type": "log", "message": f"Predicting {len(relative_paths):,} picture(s) on CPU with {cpu_threads} thread(s), {batch_size} at a time. Nothing leaves this computer."})

        batch_paths: list[str] = []
        batch_tensors = []
        unreadable: list[tuple[str, str]] = []

        def flush() -> Iterator[str]:
            nonlocal done, batch_paths, batch_tensors, unreadable
            if unreadable:
                for path, message in unreadable:
                    rows.append({"file": path, "top": [], "error": message})
                done += len(unreadable)
                unreadable = []
            if batch_tensors:
                stacked = torch.stack(batch_tensors)
                with torch.no_grad():
                    probabilities = torch.softmax(model(stacked), dim=1)
                top = torch.topk(probabilities, min(3, probabilities.shape[1]), dim=1)
                for offset, path in enumerate(batch_paths):
                    picks = []
                    for rank in range(top.indices.shape[1]):
                        index = int(top.indices[offset][rank].item())
                        picks.append({"name": names[index] if index < len(names) else f"class {index}",
                                      "percent": round(float(top.values[offset][rank].item()) * 100, 2)})
                    rows.append({"file": path, "top": picks, "error": ""})
                done += len(batch_paths)
                yield line({"type": "progress", "done": done, "total": len(relative_paths),
                            "current": batch_paths[-1], "seconds": round(time.time() - started, 1)})
            batch_paths = []
            batch_tensors = []

        for path, image, error in _load_rows_source(images_dir, relative_paths):
            if image is None:
                unreadable.append((path, error))
            else:
                picture = image.convert("RGB" if channels == 3 else "L")
                picture = picture.resize((size, size))
                array = np.asarray(picture, dtype=np.float32) / 255.0
                if array.ndim == 2:
                    tensor = torch.tensor((array - mean) / std, dtype=torch.float32).unsqueeze(0)
                else:
                    tensor = torch.tensor(((array - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)).transpose(2, 0, 1), dtype=torch.float32)
                batch_paths.append(path)
                batch_tensors.append(tensor)
            if len(batch_paths) + len(unreadable) >= batch_size:
                yield from flush()
        yield from flush()

        rows.sort(key=lambda row: row["file"])
        updated = store.save_results(job_id, rows, threshold, dataset)
        yield line({"type": "done", "jobId": job_id, "summary": updated.get("summary"),
                    "preview": rows[:MAX_PREVIEW_ROWS], "seconds": round(time.time() - started, 1),
                    "csvUrl": f"/api/predict/jobs/{job_id}/results.csv",
                    "note": "Confidence is the model's own opinion, not a guarantee. Check the review pile before trusting the results."})
    except Exception as exc:  # keep the local app alive; the job is marked failed
        try:
            store.update_meta(job_id, status="failed", error=str(exc)[:300])
        except ValueError:
            pass
        yield line({"type": "error", "message": f"Batch prediction stopped: {exc}"})
    finally:
        _TRAIN_LOCK.release()
