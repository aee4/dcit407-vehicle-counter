"""Classical vehicle counter for DCIT 407 (Group 15)."""
from .pipeline import (Settings, METHODS, make_subtractor, detect_vehicles,
                       CentroidTracker, count_vehicles, ClipConfig)

__all__ = ["Settings", "METHODS", "make_subtractor", "detect_vehicles",
           "CentroidTracker", "count_vehicles", "ClipConfig"]
