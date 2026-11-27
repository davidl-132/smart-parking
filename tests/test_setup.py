"""Smoke tests verifying project configuration, contracts, and core AI/RL stack."""

import importlib

from smart_parking.config import load_mall_config
from smart_parking.perception import SlotStateProvider
from smart_parking.schemas import ParkingSnapshot, SlotState, SlotStatus


def test_mall_layout_config_loads_expected_capacity() -> None:
    cfg = load_mall_config("configs/mall_layout.yaml")

    assert [floor.id for floor in cfg.floors] == ["B1", "B2", "B3"]
    assert all(len(floor.zones) == 4 for floor in cfg.floors)
    assert cfg.total_car_slots == 180
    assert len(cfg.slot_ids) == 180
    assert len(set(cfg.slot_ids)) == 180
    assert cfg.vehicle_types["car"].enabled is True
    assert cfg.vehicle_types["motorbike"].enabled is False


def test_parking_snapshot_metrics_and_json_roundtrip() -> None:
    snapshot = ParkingSnapshot(
        timestamp_sec=120.0,
        source="simulated_sensor",
        slots=[
            SlotState(slot_id="B1-A01", floor="B1", zone="A", status=SlotStatus.FREE),
            SlotState(slot_id="B1-A02", floor="B1", zone="A", status=SlotStatus.OCCUPIED),
            SlotState(slot_id="B1-A03", floor="B1", zone="A", status=SlotStatus.RESERVED),
            SlotState(slot_id="B1-A04", floor="B1", zone="A", status=SlotStatus.FREE),
        ],
    )

    assert snapshot.total_slots == 4
    assert snapshot.free_slots == 2
    assert snapshot.occupancy_rate == 0.5

    payload = snapshot.model_dump_json()
    restored = ParkingSnapshot.model_validate_json(payload)
    assert restored == snapshot
    assert issubclass(SlotStateProvider, object)


def test_core_ai_libraries_importable() -> None:
    required_modules = [
        "gymnasium",
        "torch",
        "stable_baselines3",
        "sb3_contrib",
        "lightgbm",
        "pydantic",
    ]
    for module_name in required_modules:
        module = importlib.import_module(module_name)
        assert module is not None
