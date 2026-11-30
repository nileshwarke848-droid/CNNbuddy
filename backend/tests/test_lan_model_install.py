import sys
import types

from app.lan_model import BUNDLE_FORMAT, install_bundle


class _FakeTensor:
    shape = (10, 784)
    dtype = "float32"
    layout = "strided"

    def is_floating_point(self):
        return True

    def numel(self):
        return 7840


class _FakeFinite:
    def all(self):
        return self

    def item(self):
        return True


class _FakeModel:
    def __init__(self, tensor):
        self.tensor = tensor

    def cpu(self):
        return self

    def parameters(self):
        return [self.tensor]

    def state_dict(self):
        return {"classifier.weight": self.tensor}

    def load_state_dict(self, state, strict=True):
        assert strict is True
        assert set(state) == {"classifier.weight"}


def _bundle(tensor):
    return {
        "format": BUNDLE_FORMAT, "version": 1, "session_id": "d8f39a01272041b793ceec9cc3fbb16f",
        "dataset": "mnist",
        "layers": [{"type": "flatten"}, {"type": "dense", "params": {"units": 10}}],
        "training": {"epochs": 3, "batchSize": 16, "learningRate": 0.001, "optimizer": "adam"},
        "metrics": {"accuracy": 0.9, "valAccuracy": 0.88},
        "torch_version": "2.5.1+cpu",
        "model_spec": {"inputChannels": 1, "inputSize": 28, "numClasses": 10},
        "preprocessing": "mnist-to-tensor-normalize-0.1307-0.3081-v1",
        "model_state_dict": {"classifier.weight": tensor},
    }


def _install_fake_torch(monkeypatch, tensor):
    torch = types.ModuleType("torch")
    torch.is_tensor = lambda value: isinstance(value, _FakeTensor)
    torch.isfinite = lambda _value: _FakeFinite()
    torch.save = lambda _state, path: open(path, "wb").write(b"weights-only test state")
    model_module = types.ModuleType("app.model")
    model_module.build_model = lambda *_args, **_kwargs: _FakeModel(tensor)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "app.model", model_module)


def test_install_atomically_replaces_weights_and_keeps_backup(tmp_path, monkeypatch):
    tensor = _FakeTensor()
    _install_fake_torch(monkeypatch, tensor)
    path = tmp_path / "model.pt"
    path.write_bytes(b"old local model")

    result = install_bundle(_bundle(tensor), str(path), mode="replace")

    assert result["backupCreated"] is True
    assert path.read_bytes() == b"weights-only test state"
    assert (tmp_path / "model.pt.previous").read_bytes() == b"old local model"


def test_invalid_tensor_shape_never_changes_existing_weights(tmp_path, monkeypatch):
    expected = _FakeTensor()
    incoming = _FakeTensor()
    incoming.shape = (3, 28, 28)
    _install_fake_torch(monkeypatch, expected)
    path = tmp_path / "model.pt"
    path.write_bytes(b"must remain unchanged")

    try:
        install_bundle(_bundle(incoming), str(path), mode="replace")
    except ValueError as exc:
        assert "shape, dtype, or layout" in str(exc)
    else:
        raise AssertionError("shape-incompatible weights should be rejected")
    assert path.read_bytes() == b"must remain unchanged"
    assert not (tmp_path / "model.pt.previous").exists()
