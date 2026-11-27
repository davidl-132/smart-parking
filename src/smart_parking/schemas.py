"""Shared data contracts across perception, forecasting, simulation, RL, and API layers."""

from enum import StrEnum

from pydantic import BaseModel, Field


class VehicleType(StrEnum):
    """Supported vehicle categories (cars first; motorbikes planned)."""

    CAR = "car"
    MOTORBIKE = "motorbike"


class SlotStatus(StrEnum):
    """Occupancy state of an individual parking slot."""

    FREE = "free"
    OCCUPIED = "occupied"
    RESERVED = "reserved"
    OUT_OF_SERVICE = "out_of_service"


class SlotState(BaseModel):
    """State of a single parking slot emitted by any perception provider."""

    slot_id: str
    floor: str
    zone: str
    status: SlotStatus
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ParkingSnapshot(BaseModel):
    """Point-in-time snapshot of the entire parking facility."""

    timestamp_sec: float = Field(ge=0.0)
    source: str = Field(description="Provider identifier, e.g. 'simulated_sensor' or 'yolo_camera'")
    slots: list[SlotState]

    @property
    def total_slots(self) -> int:
        return len(self.slots)

    @property
    def free_slots(self) -> int:
        return sum(1 for slot in self.slots if slot.status == SlotStatus.FREE)

    @property
    def occupancy_rate(self) -> float:
        if not self.slots:
            return 0.0
        occupied = sum(1 for slot in self.slots if slot.status != SlotStatus.FREE)
        return occupied / len(self.slots)


class AllocationRequest(BaseModel):
    """Incoming request when a vehicle arrives at a mall parking entrance."""

    vehicle_id: str
    vehicle_type: VehicleType = VehicleType.CAR
    entrance_id: str
    destination: str
    timestamp_sec: float = Field(ge=0.0)


class AllocationRecommendation(BaseModel):
    """Decision output produced by a baseline policy or RL agent."""

    vehicle_id: str
    slot_id: str | None = None
    floor: str | None = None
    zone: str | None = None
    estimated_drive_sec: float = Field(ge=0.0)
    estimated_walk_m: float = Field(ge=0.0)
    accepted: bool
    policy_name: str
