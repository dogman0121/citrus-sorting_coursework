from enum import StrEnum
from dataclasses import dataclass
from PIL import Image

class CitrusFruit(StrEnum):
    ORANGE = "orange"
    MANDARIN = "mandarin"
    LEMON = "lemon"
    LIME = "lime"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class PredictionResult:
    class_: CitrusFruit
    confidence: float


@dataclass(frozen=True, slots=True)
class ClassPrediction:
    class_id: int
    class_name: str
    confidence: float


@dataclass(frozen=True, slots=True)
class Img:
    uuid: str
    image: Image.Image