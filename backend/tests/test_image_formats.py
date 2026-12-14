"""Which picture formats CNNbuddy accepts, and what it says when it cannot.

Pure Python: backend/app/image_formats.py imports Pillow only inside open_image(),
so these rules are testable on a machine with no image libraries at all. Each test
pins ONE plugin state, because the two states give different (and both honest)
answers.
"""
import io

import pytest

from app import image_formats


@pytest.fixture
def no_heif(monkeypatch):
    """The optional pillow-heif plugin is not installed."""
    monkeypatch.setattr(image_formats, "_heif_state", False)


@pytest.fixture
def with_heif(monkeypatch):
    """The plugin is installed and registered."""
    monkeypatch.setattr(image_formats, "_heif_state", True)


def test_tiff_and_gif_are_accepted_without_any_plugin(no_heif):
    for name in ("scan.tif", "scan.TIFF", "anim.gif", "photo.jpg", "shot.png", "art.webp", "old.bmp"):
        assert image_formats.is_accepted(name), name
        assert image_formats.refusal_for(name) == ""


def test_heic_is_refused_by_name_when_the_plugin_is_missing(no_heif):
    assert ".heic" not in image_formats.accepted_extensions()
    assert not image_formats.is_accepted("IMG_0001.heic")
    message = image_formats.refusal_for("IMG_0001.heic")
    assert "pillow-heif" in message and "install.sh" in message      # names the fix, not a shrug
    note = image_formats.format_note()
    assert "TIFF" in note and "GIF" in note and "first frame" in note
    assert "pillow-heif" in note                                     # says HEIC is not ready yet


def test_heic_is_accepted_when_the_plugin_is_installed(with_heif):
    assert ".heic" in image_formats.accepted_extensions()
    assert image_formats.is_accepted("IMG_0001.heic")
    assert image_formats.refusal_for("IMG_0001.heic") == ""
    note = image_formats.format_note()
    assert "HEIC" in note and "first frame" in note
    assert "pillow-heif" not in note                                 # no nagging once it works


def test_looks_like_heic_does_not_depend_on_the_plugin(no_heif):
    assert image_formats.looks_like_heic("a/b/photo.HEIF")
    assert not image_formats.looks_like_heic("photo.jpg")


def test_non_pictures_get_a_useful_answer_instead_of_a_shrug(no_heif):
    assert "spreadsheet instead" in image_formats.refusal_for("sales.xlsx").lower()
    assert "csv" in image_formats.refusal_for("sales.xls").lower()
    assert "PDF" in image_formats.refusal_for("report.pdf")
    assert "png" in image_formats.refusal_for("logo.svg")
    assert "Video is not supported" in image_formats.refusal_for("clip.mp4")
    assert "Audio is not supported" in image_formats.refusal_for("song.mp3")
    assert "not a picture format" in image_formats.refusal_for("weights.pt")
    assert "no extension" in image_formats.refusal_for("README")


def test_accepted_extensions_are_all_lowercase_and_dotted(no_heif):
    for ext in image_formats.accepted_extensions():
        assert ext.startswith(".") and ext == ext.lower()


def test_prediction_uploads_use_the_same_rules(no_heif):
    from app.predict import is_image_name

    assert is_image_name("scan.tiff") and is_image_name("anim.gif") and is_image_name("photo.JPG")
    assert not is_image_name("sales.xlsx") and not is_image_name("notes.txt")


def test_open_image_checks_pixel_cap_before_decoding(monkeypatch):
    from PIL import Image

    class _FakeImage:
        size = (11, 10)
        is_animated = False

        def __init__(self):
            self.loaded = False
            self.closed = False

        def load(self):
            self.loaded = True

        def close(self):
            self.closed = True

    fake = _FakeImage()
    monkeypatch.setattr(Image, "open", lambda _source: fake)
    with pytest.raises(image_formats.ImagePixelLimitError):
        image_formats.open_image(io.BytesIO(b"unused"), max_pixels=100)
    assert fake.closed and not fake.loaded
