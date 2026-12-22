from src.check_installation import (
    valid_file,
    has_photos,
    check_models,
    check_real_photos,
    check_experiment_data,
)


def create_file(path, content=b"test"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def test_missing_file(tmp_path):
    assert not valid_file(tmp_path / "missing.pt")


def test_empty_file(tmp_path):
    path = tmp_path / "empty.pt"
    path.touch()
    assert not valid_file(path)


def test_valid_file(tmp_path):
    path = tmp_path / "model.pt"
    create_file(path)
    assert valid_file(path)


def test_empty_photo_folder(tmp_path):
    assert not has_photos(tmp_path)


def test_photo_folder(tmp_path):
    create_file(tmp_path / "garment.PNG")
    assert has_photos(tmp_path)


def test_missing_models(tmp_path):
    problems = check_models(tmp_path)
    assert len(problems) == 2


def test_app_models_ready(tmp_path):
    create_file(
        tmp_path / "models/category_resnet18_v2.pt"
    )
    create_file(
        tmp_path / "models/pattern_resnet18.pt"
    )
    assert check_models(tmp_path) == []


def test_full_check_requires_both_category_models(tmp_path):
    create_file(
        tmp_path / "models/category_resnet18_v2.pt"
    )
    create_file(
        tmp_path / "models/pattern_resnet18.pt"
    )

    problems = check_models(tmp_path, full=True)
    assert problems == [
        "Missing model: category_resnet18.pt"
    ]


def test_missing_photo_labels(tmp_path):
    assert check_real_photos(tmp_path) == [
        "Missing real_photos_labels.csv"
    ]


def test_missing_labelled_photo(tmp_path):
    labels = tmp_path / "data/real_photos_labels.csv"
    create_file(labels, b"file,category\nshirt.png,shirt\n")

    assert check_real_photos(tmp_path) == [
        "Missing real photo: shirt.png"
    ]


def test_all_labelled_photos_present(tmp_path):
    labels = tmp_path / "data/real_photos_labels.csv"
    create_file(labels, b"file,category\nshirt.png,shirt\n")
    create_file(
        tmp_path / "data/raw/real_photos/shirt.png"
    )

    assert check_real_photos(tmp_path) == []


def test_invalid_photo_labels(tmp_path):
    labels = tmp_path / "data/real_photos_labels.csv"
    create_file(labels, b"category\nshirt\n")

    assert check_real_photos(tmp_path) == [
        "Invalid photo labels: missing file column"
    ]


def test_missing_experiment_data(tmp_path):
    problems = check_experiment_data(tmp_path)

    assert "Missing test-condition photos" in problems
    assert "Missing real_photos_labels.csv" in problems
    assert "Missing Fashionpedia file: val_test2020.zip" in problems
