
from functools import lru_cache
from django.conf import settings

from .dto import Img
from .engine import CitrusClassifier

@lru_cache(maxsize=1)
def get_classifier() -> CitrusClassifier:
    return CitrusClassifier(
        weights_path=settings.ML_WEIGHTS_PATH,
        threshold=settings.ML_CONFIDENCE_THRESHOLD,
    )

def classify_citrus(frame: Img):
    classifier = get_classifier()
    return classifier.classify(frame)