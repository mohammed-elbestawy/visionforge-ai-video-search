"""VisionForge - AI Video Search.

Find the moments a person appears in a video: give a reference photo, get
timestamps back.
"""

__version__ = "1.0.0"

from .engine import FaceEngine, ReferenceFace  # noqa: F401
from .video import SearchResult, Segment, search_video  # noqa: F401
