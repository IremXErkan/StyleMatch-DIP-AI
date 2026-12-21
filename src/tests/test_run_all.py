"""Tests for the one-command experiment runner (planning only, nothing is run)."""

import importlib.util
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "run_all.py"
spec = importlib.util.spec_from_file_location("run_all", SCRIPT)
run_all = importlib.util.module_from_spec(spec)
sys.modules["run_all"] = run_all          # dataclasses need the module registered
spec.loader.exec_module(run_all)


def test_missing_inputs_are_skipped_with_a_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(run_all, "DATA", tmp_path / "no_data")
    monkeypatch.setattr(run_all, "PHOTOS", tmp_path / "no_photos")
    monkeypatch.setattr(run_all, "RAW_CSV", tmp_path / "raw.csv")
    monkeypatch.setattr(run_all, "REAL_PHOTOS", tmp_path / "no_real")
    monkeypatch.setattr(run_all, "REAL_ABLATION", tmp_path / "abl")
    monkeypatch.setattr(run_all, "LIGHTING_DATA", tmp_path / "no_lighting_data")
    monkeypatch.setattr(run_all, "LIGHTING_MODELS", (tmp_path / "no_model",))
    monkeypatch.setattr(run_all, "ROOT", tmp_path)
    steps = {s.name: s for s in run_all.plan(quick=True)}
    assert steps["Texture figures"].args == ["texture_figures.py"]
    for name in ("Color ablation (figures only)", "Classic classifiers vs CNN",
                 "Real photo check", "Real photo test",
                 "Color ablation, real photos (figures only)", "Lighting classification"):
        assert steps[name].args is None and steps[name].reason
    assert run_all.main(["--quick", "--dry-run"]) == 0


def test_full_mode_uses_real_photos_and_data_when_present(tmp_path, monkeypatch):
    data, photos = tmp_path / "data", tmp_path / "photos"
    (data / "crops").mkdir(parents=True)
    (data / "labels.csv").write_text("file\n")
    photos.mkdir()
    (photos / "i001_warm_plain.jpg").write_bytes(b"x")
    monkeypatch.setattr(run_all, "DATA", data)
    monkeypatch.setattr(run_all, "PHOTOS", photos)
    monkeypatch.setattr(run_all, "REAL_PHOTOS", photos)
    labels = tmp_path / "labels.csv"
    labels.write_text("file,category,pattern,description\n")
    monkeypatch.setattr(run_all, "REAL_LABELS", labels)
    steps = {s.name: s for s in run_all.plan(quick=False)}
    assert "--real-sets" in steps["Color ablation"].args
    assert steps["Classic classifiers vs CNN"].args[:1] == ["classic_classifiers.py"]
    assert steps["Real photo check"].args == ["real_photo_check.py"]
    assert steps["Real photo test"].args == ["real_photo_eval.py"]
    assert steps["Color ablation, real photos"].args[:3] == ["color_ablation.py", "--images",
                                                             str(photos)]


def test_lighting_classification_requires_every_input(tmp_path, monkeypatch):
    data, photos, models = tmp_path / "v2", tmp_path / "photos", tmp_path / "models"
    (data / "crops").mkdir(parents=True)
    (data / "labels.csv").write_text("file\n")
    photos.mkdir()
    (photos / "one.jpg").write_bytes(b"x")
    models.mkdir()
    model_paths = tuple(models / name for name in ("cat2.pt", "cat1.pt", "pat.pt"))
    for path in model_paths:
        path.write_bytes(b"x")
    labels = tmp_path / "real.csv"
    labels.write_text("file,category,pattern\n")
    monkeypatch.setattr(run_all, "LIGHTING_DATA", data)
    monkeypatch.setattr(run_all, "LIGHTING_MODELS", model_paths)
    monkeypatch.setattr(run_all, "REAL_PHOTOS", photos)
    monkeypatch.setattr(run_all, "REAL_LABELS", labels)
    assert run_all.lighting_step(False).args == ["lighting_classification.py"]
    assert run_all.lighting_step(True).args is None


def test_segmentation_comparison_makes_the_sample_first(tmp_path, monkeypatch):
    raw, sample = tmp_path / "fp", tmp_path / "seg"
    monkeypatch.setattr(run_all, "ROOT", tmp_path)
    monkeypatch.setattr(run_all, "FASHIONPEDIA", raw)
    monkeypatch.setattr(run_all, "SEG_SAMPLE", sample)
    monkeypatch.setattr(run_all, "SEG_RAW_CSV", tmp_path / "seg_raw.csv")
    steps = run_all.segmentation_steps(quick=False)
    assert len(steps) == 1 and steps[0].args is None and "fashionpedia" in steps[0].reason.lower()
    raw.mkdir()
    (raw / "instances_attributes_val2020.json").write_text("{}")
    (raw / "val_test2020.zip").write_bytes(b"")
    assert [s.args[0] for s in run_all.segmentation_steps(quick=False)] == [
        "fashionpedia_masks.py", "segmentation_comparison.py"]
    sample.mkdir()
    (sample / "samples.csv").write_text("id\n")
    assert [s.args for s in run_all.segmentation_steps(quick=False)] == [
        ["segmentation_comparison.py"]]
    quick = run_all.segmentation_steps(quick=True)
    assert quick[0].args is None and quick[0].reason
    (tmp_path / "seg_raw.csv").write_text("id\n")
    assert run_all.segmentation_steps(quick=True)[0].args == [
        "segmentation_comparison.py", "--figures-only"]


def test_gradcam_step_needs_photos_and_both_models(tmp_path, monkeypatch):
    photos, labels = tmp_path / "photos", tmp_path / "real.csv"
    photos.mkdir()
    (photos / "one.png").write_bytes(b"x")
    labels.write_text("file,category,pattern\n")
    category, pattern = tmp_path / "cat.pt", tmp_path / "pat.pt"
    monkeypatch.setattr(run_all, "REAL_PHOTOS", photos)
    monkeypatch.setattr(run_all, "REAL_LABELS", labels)
    monkeypatch.setattr(run_all, "GRADCAM_MODELS", ((tmp_path / "v2.pt", category), (pattern,)))
    category.write_bytes(b"x")
    assert run_all.gradcam_step().args is None
    pattern.write_bytes(b"x")
    assert run_all.gradcam_step().args == ["gradcam_figures.py"]
    assert any(s.name == "Grad-CAM" for s in run_all.plan(quick=True))
