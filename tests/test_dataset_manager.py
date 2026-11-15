import io
import os
import zipfile
from PIL import Image, ImageDraw
import pytest
from core.dataset_manager import DatasetManager

@pytest.fixture
def dummy_raw_dataset(tmp_path):
    base_dir = tmp_path / "data"
    for stage, classes in [
        ("stage1", ["plant", "not_plant"]),
        ("stage2", ["invasive", "non_invasive"]),
    ]:
        for cls in classes:
            folder = base_dir / "raw" / stage / cls
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(10):
                img = Image.new("RGB", (800, 600), color=(20, 40, 60))
                draw = ImageDraw.Draw(img)
                # Distinct vertical stripes and 2D blocks per index so horizontal gradient dHash is non-zero
                stripe_w = 40 + (i % 5) * 20
                for x in range(0, 800, stripe_w * 2):
                    draw.rectangle([x, 0, x + stripe_w, 600], fill=((i * 23 + 80) % 255, 180, (255 - i * 19) % 255))
                bx = (i * 73) % 600
                by = (i * 59) % 420
                draw.rectangle([bx, by, bx + 150, by + 150], fill=(240, (i * 31) % 255, 30))
                img.save(folder / f"img_{i}.jpg")
    return str(base_dir)

def test_dataset_stats_and_downsample(dummy_raw_dataset):
    dm = DatasetManager(base_data_dir=dummy_raw_dataset)
    stats = dm.get_dataset_stats()
    assert stats["stage1"]["plant"] == 10
    assert stats["stage1"]["not_plant"] == 10
    assert stats["stage2"]["invasive"] == 10
    assert stats["stage2"]["non_invasive"] == 10

def test_downsample_single_image(tmp_path):
    dm = DatasetManager(base_data_dir=str(tmp_path))
    src = str(tmp_path / "large.jpg")
    dest = str(tmp_path / "small.jpg")
    img = Image.new("RGB", (1200, 900), color=(255, 0, 0))
    img.save(src)

    success = dm.downsample_and_save_image(src, dest, max_size=448)
    assert success is True
    assert os.path.exists(dest)
    with Image.open(dest) as out_img:
        w, h = out_img.size
        assert max(w, h) <= 448

def test_split_and_training_pack_generation(dummy_raw_dataset):
    dm = DatasetManager(base_data_dir=dummy_raw_dataset)
    result = dm.process_and_split_dataset(test_ratio=0.30, seed=42)
    assert result["stage1"]["train"] == 14
    assert result["stage1"]["test"] == 6

    # Verify locked test directory has images
    test_plant_dir = os.path.join(dummy_raw_dataset, "test_dataset", "stage1", "plant")
    assert os.path.exists(test_plant_dir)
    assert len(os.listdir(test_plant_dir)) == 3

    # Verify training pack zip was created and contains only training samples
    packs = dm.create_student_training_packs()
    assert os.path.exists(packs["stage1"])
    with zipfile.ZipFile(packs["stage1"], "r") as z:
        names = z.namelist()
        assert any("plant/" in n for n in names)
        # Should contain exactly 14 training images
        assert len([n for n in names if not n.endswith("/")]) == 14


def _make_png_bytes(size=(100, 100), color=(10, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_save_uploaded_images_valid_collision_and_invalid(tmp_path):
    dm = DatasetManager(base_data_dir=str(tmp_path))
    png_bytes = _make_png_bytes()

    saved, errors = dm.save_uploaded_images(
        "stage1",
        "plant",
        [
            ("../../weird name!.png", png_bytes),
            ("weird name!.png", png_bytes),
            ("corrupt.jpg", b"not-an-image"),
        ],
    )

    assert saved == 2
    assert len(errors) == 1
    assert "corrupt.jpg" in errors[0]

    plant_dir = tmp_path / "raw" / "stage1" / "plant"
    saved_files = sorted(os.listdir(plant_dir))
    assert len(saved_files) == 2
    assert all(f.endswith(".jpg") for f in saved_files)
    assert dm.get_dataset_stats()["stage1"]["plant"] == 2


def test_save_uploaded_images_rejects_bad_stage_or_class(tmp_path):
    dm = DatasetManager(base_data_dir=str(tmp_path))
    with pytest.raises(ValueError):
        dm.save_uploaded_images("unknown_stage", "plant", [])
    with pytest.raises(ValueError):
        dm.save_uploaded_images("stage1", "wrong_class", [])
