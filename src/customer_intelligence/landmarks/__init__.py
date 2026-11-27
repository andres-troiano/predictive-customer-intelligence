"""M1.C point-in-time customer landmark analytical datasets."""

from customer_intelligence.landmarks.config import M1CConfig, load_m1c_config
from customer_intelligence.landmarks.construct import build_customer_landmark_records
from customer_intelligence.landmarks.protocol import (
    TemporalPartition,
    assign_partition,
    frozen_protocol,
)

__all__ = [
    "M1CConfig",
    "load_m1c_config",
    "build_customer_landmark_records",
    "TemporalPartition",
    "assign_partition",
    "frozen_protocol",
]
