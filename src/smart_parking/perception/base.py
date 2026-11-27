"""Abstract interface for parking slot state providers."""

from abc import ABC, abstractmethod

from smart_parking.schemas import ParkingSnapshot


class SlotStateProvider(ABC):
    """Contract implemented by both simulated sensors and camera/YOLO detectors."""

    @abstractmethod
    def get_snapshot(self, timestamp_sec: float) -> ParkingSnapshot:
        """Return the current occupancy snapshot of all parking slots."""
