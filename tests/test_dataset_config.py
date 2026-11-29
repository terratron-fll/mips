import json
import pytest
from core.dataset_config import StageConfig, DatasetConfig, DatasetRegistry, SubsetConfig
from core.r2_sync import FakeS3Client, R2SyncManager


def test_default_presets_seeded_and_loaded(tmp_path):
    ds_dir = str(tmp_path / "datasets")
    registry = DatasetRegistry(datasets_dir=ds_dir)
    datasets = registry.list_datasets()
    ids = {d.id for d in datasets}
    assert "invasive_plants" in ids
    assert "tutorial_cat" in ids

    invasive = registry.get_dataset("invasive_plants")
    assert invasive is not None
    assert invasive.has_pipeline is True
    assert invasive.stages["stage1"].classes == ["plant", "not_plant"]
    assert invasive.stages["stage1"].targets == {"plant": 1, "not_plant": 0}


def test_infer_dataset_id_for_legacy_stages():
    assert DatasetRegistry.infer_dataset_id("intro") == "tutorial_cat"
    assert DatasetRegistry.infer_dataset_id("stage1") == "invasive_plants"
    assert DatasetRegistry.infer_dataset_id("stage2") == "invasive_plants"
    assert DatasetRegistry.infer_dataset_id("pipeline") == "invasive_plants"


def test_slug_validation_and_duplicate_rejection(tmp_path):
    registry = DatasetRegistry(datasets_dir=str(tmp_path / "datasets"))
    assert DatasetRegistry.slugify("Waste Sorting!") == "waste_sorting"
    assert DatasetRegistry.validate_slug("waste_sorter-1") is True
    assert DatasetRegistry.validate_slug("../bad") is False
    assert DatasetRegistry.validate_slug("has space") is False

    custom = DatasetConfig(
        id="waste_sorter",
        name="Waste Sorting",
        icon="♻️",
        description="Recyclable vs trash",
        stages={
            "stage1": StageConfig(
                stage_id="stage1",
                name="Recyclable vs Trash",
                pos_label="recyclable",
                neg_label="trash",
            )
        },
    )
    registry.register_dataset(custom)

    with pytest.raises(ValueError, match="already exists"):
        registry.register_dataset(custom)


def test_register_dataset_persists_per_dataset_config_and_pushes_to_r2(tmp_path):
    s3 = FakeS3Client()
    sync = R2SyncManager(s3_client=s3, bucket="mips", local_data_dir=str(tmp_path))
    registry = DatasetRegistry(datasets_dir=str(tmp_path / "datasets"), r2_sync=sync)

    custom = DatasetConfig(
        id="pollinators",
        name="Pollinators",
        icon="🐝",
        description="Bee vs wasp",
        stages={
            "stage1": StageConfig(
                stage_id="stage1",
                name="Bee vs Wasp",
                pos_label="bee",
                neg_label="wasp",
            )
        },
    )
    registry.register_dataset(custom)

    cfg_path = tmp_path / "datasets" / "pollinators" / "config.json"
    assert cfg_path.exists()
    assert "datasets/pollinators/config.json" in s3.objects

    registry2 = DatasetRegistry(datasets_dir=str(tmp_path / "datasets"))
    loaded = registry2.get_dataset("pollinators")
    assert loaded is not None
    assert loaded.stages["stage1"].pos_label == "bee"


def test_subset_config_and_default_seeding():
    import pytest
    from core.dataset_config import DatasetConfig, DatasetRegistry, StageConfig, SubsetConfig

    sub = SubsetConfig(subset_id="field_a", name="Field A")
    assert sub.to_dict() == {"subset_id": "field_a", "name": "Field A"}
    assert SubsetConfig.from_dict({"subset_id": "field_a", "name": "Field A"}) == sub

    ds = DatasetConfig(
        id="weed-cam-1",
        name="Weed Cam",
        stages={
            "stage-1": StageConfig(
                stage_id="stage-1", name="Stage 1", pos_label="pos-1", neg_label="neg"
            )
        },
    )
    assert "default" in ds.subsets
    assert ds.subsets["default"] == SubsetConfig("default", "Default Cohort")

    raw = ds.to_dict()
    assert raw["subsets"] == {"default": {"subset_id": "default", "name": "Default Cohort"}}

    legacy_raw = dict(raw)
    legacy_raw.pop("subsets")
    reloaded = DatasetConfig.from_dict(legacy_raw)
    assert reloaded.subsets == {"default": SubsetConfig("default", "Default Cohort")}

    empty_raw = dict(raw)
    empty_raw["subsets"] = {}
    reloaded_empty = DatasetConfig.from_dict(empty_raw)
    assert reloaded_empty.subsets == {"default": SubsetConfig("default", "Default Cohort")}

    assert DatasetRegistry.validate_slug("weed-cam-1") is True
    assert DatasetRegistry.validate_subset_slug("night_rain_2") is True
    assert DatasetRegistry.validate_subset_slug("night__rain") is False
    assert DatasetRegistry.validate_subset_slug("night-rain") is False
    assert DatasetRegistry.validate_subset_slug("") is False

    assert DatasetRegistry.slugify_subset(" Night  Rain - 2 ") == "night_rain_2"
    assert DatasetRegistry.slugify_subset("foo__bar___baz") == "foo_bar_baz"
    assert DatasetRegistry.slugify_subset("---___---") == ""


def test_add_subset_pulls_remote_config_and_validates(tmp_path):
    import json
    import pytest
    from core.dataset_config import DatasetConfig, DatasetRegistry, StageConfig, SubsetConfig
    from core.r2_sync import FakeS3Client, R2SyncManager

    data_dir = tmp_path / "data"
    fake_s3 = FakeS3Client()
    r2_a = R2SyncManager(s3_client=fake_s3, bucket="bkt", local_data_dir=str(data_dir / "a"))
    r2_b = R2SyncManager(s3_client=fake_s3, bucket="bkt", local_data_dir=str(data_dir / "b"))

    reg_a = DatasetRegistry(datasets_dir=str(data_dir / "a" / "datasets"), r2_sync=r2_a)
    reg_b = DatasetRegistry(datasets_dir=str(data_dir / "b" / "datasets"), r2_sync=r2_b)

    ds = DatasetConfig(
        id="citrus",
        name="Citrus",
        stages={
            "stage1": StageConfig(
                stage_id="stage1", name="Stage 1", pos_label="canker", neg_label="healthy"
            )
        },
    )
    reg_a.register_dataset(ds)

    # Simulate client B having stale local config before client A adds "orchard_north"
    stale_path = data_dir / "b" / "datasets" / "citrus" / "config.json"
    stale_path.parent.mkdir(parents=True, exist_ok=True)
    stale_path.write_text(json.dumps(ds.to_dict()), encoding="utf-8")

    reg_a.add_subset("citrus", SubsetConfig("orchard_north", "Orchard North"))
    updated_b = reg_b.add_subset("citrus", SubsetConfig("orchard_south", "Orchard South"))

    assert set(updated_b.subsets.keys()) == {"default", "orchard_north", "orchard_south"}
    remote_cfg = json.loads(fake_s3.objects["datasets/citrus/config.json"].decode("utf-8"))
    assert set(remote_cfg["subsets"].keys()) == {"default", "orchard_north", "orchard_south"}

    with pytest.raises(ValueError):
        reg_b.add_subset("missing_ds", SubsetConfig("s1", "S1"))
    with pytest.raises(ValueError):
        reg_b.add_subset("citrus", SubsetConfig("bad__slug", "Bad"))
    with pytest.raises(ValueError):
        reg_b.add_subset("citrus", SubsetConfig("orchard_south", "Duplicate"))
    with pytest.raises(ValueError):
        reg_b.add_subset("citrus", SubsetConfig("valid_id", "   "))


def test_missing_builtin_preset_seeded_when_r2_has_partial_configs(tmp_path):
    s3 = FakeS3Client()
    custom_tutorial = DatasetConfig(
        id="tutorial_cat",
        name="Tutorial: Cat vs Not-Cat",
        icon="🐱",
        description="Onboarding Hello World dataset.",
        has_pipeline=False,
        split_version=3,
        stages={
            "intro": StageConfig(
                stage_id="intro",
                name="Tutorial: Cat vs Not-Cat",
                pos_label="cat",
                neg_label="not_cat",
            )
        },
        subsets={
            "default": SubsetConfig("default", "Default Cohort"),
            "extra_cohort": SubsetConfig("extra_cohort", "Extra Cohort"),
        },
    )
    s3.put_object(
        Bucket="mips",
        Key="datasets/tutorial_cat/config.json",
        Body=json.dumps(custom_tutorial.to_dict()).encode("utf-8"),
    )

    sync = R2SyncManager(s3_client=s3, bucket="mips", local_data_dir=str(tmp_path))
    sync.pull_metadata()

    registry = DatasetRegistry(datasets_dir=str(tmp_path / "datasets"), r2_sync=sync)

    assert [d.id for d in registry.list_datasets()] == ["invasive_plants", "tutorial_cat"]

    loaded_tutorial = registry.get_dataset("tutorial_cat")
    assert loaded_tutorial is not None
    assert loaded_tutorial.split_version == 3
    assert "extra_cohort" in loaded_tutorial.subsets
    assert "datasets/invasive_plants/config.json" not in s3.objects
