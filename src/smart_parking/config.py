"""Configuration schema and loader for the multi-floor mall parking layout."""

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class EntranceConfig(BaseModel):
    """Entrance gate configuration."""

    id: str
    entry_floor: str
    base_entry_delay_sec: float = Field(ge=0.0)


class ExitConfig(BaseModel):
    """Exit gate configuration."""

    id: str
    exit_floor: str


class DestinationConfig(BaseModel):
    """Mall interior destination (e.g., elevator bank or anchor store)."""

    id: str
    label: str
    primary_zone: str


class RampConfig(BaseModel):
    """Inter-floor ramp connection and congestion parameters."""

    from_floor: str
    to_floor: str
    travel_time_sec: float = Field(gt=0.0)
    congestion_threshold: int = Field(ge=1)
    congestion_penalty_per_vehicle_sec: float = Field(ge=0.0)


class ZoneConfig(BaseModel):
    """Parking zone within a floor."""

    id: str
    car_slots: int = Field(gt=0)
    drive_time_from_floor_entry_sec: float = Field(ge=0.0)
    walk_distance_m: dict[str, float]


class FloorConfig(BaseModel):
    """Single parking floor containing multiple zones."""

    id: str
    level_index: int = Field(ge=1)
    zones: list[ZoneConfig]


class RewardWeightsConfig(BaseModel):
    """Weights for the multi-objective RL reward function."""

    drive_time: float = Field(ge=0.0)
    walk_distance: float = Field(ge=0.0)
    congestion: float = Field(ge=0.0)
    reject_penalty: float = Field(ge=0.0)
    balance_bonus: float = Field(ge=0.0)


class VehicleTypeConfig(BaseModel):
    """Vehicle capacity configuration for cars and future motorbike expansion."""

    enabled: bool
    slot_units: float = Field(gt=0.0)


class MallLayoutConfig(BaseModel):
    """Top-level configuration for the mall parking facility."""

    mall_name: str
    version: str
    entrances: list[EntranceConfig]
    exits: list[ExitConfig]
    destinations: list[DestinationConfig]
    ramps: list[RampConfig]
    floors: list[FloorConfig]
    reward_weights: RewardWeightsConfig
    vehicle_types: dict[str, VehicleTypeConfig]

    @property
    def total_car_slots(self) -> int:
        return sum(zone.car_slots for floor in self.floors for zone in floor.zones)

    @property
    def slot_ids(self) -> list[str]:
        return [
            f"{floor.id}-{zone.id}{idx:02d}"
            for floor in self.floors
            for zone in floor.zones
            for idx in range(1, zone.car_slots + 1)
        ]


def load_mall_config(path: str | Path = "configs/mall_layout.yaml") -> MallLayoutConfig:
    """Load and validate a mall parking YAML configuration file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f)
    return MallLayoutConfig.model_validate(raw_data)
