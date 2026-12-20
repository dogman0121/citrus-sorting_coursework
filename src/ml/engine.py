import logging
import os
from pathlib import Path
from PIL import Image

os.environ.setdefault("YOLO_OFFLINE", "True")
os.environ.setdefault("ULTRALYTICS_OFFLINE", "True")

from ultralytics import YOLO

from .dto import CitrusFruit, ClassPrediction, Img, PredictionResult

logger = logging.getLogger(__name__)


class CitrusClassifier:
    citrus_labels: dict[str, CitrusFruit] = {
        "orange": CitrusFruit.ORANGE,
        "mandarin": CitrusFruit.MANDARIN,
        "lemon": CitrusFruit.LEMON,
        "lime": CitrusFruit.LIME,
    }

    def __init__(
        self,
        weights_path: str | Path,
        threshold: float = 0.75,
    ) -> None:
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(f"Файл весов модели не найден: {path}")

        self.model = YOLO(str(path), task="classify")
        self._threshold = threshold

    def _get_model_results(self, frame: Image.Image):
        return self.model.predict(frame, verbose=False)

    def _validate_model_result(self, result) -> list[ClassPrediction]:
        if result.probs is None:
            return []

        scores = result.probs.data.cpu().numpy()

        predictions = [
            ClassPrediction(
                class_id=idx,
                class_name=result.names[idx],
                confidence=float(score),
            )
            for idx, score in enumerate(scores)
            if score >= self._threshold
        ]

        predictions.sort(key=lambda item: item.confidence, reverse=True)
        return predictions

    def classify(self, frame: Img) -> PredictionResult:
        logger.info("CLASSIFICATION_MODEL: Получено изображение %s. Начало обработки.", frame.uuid)

        try:
            result = self._get_model_results(frame.image)[0]
            classification_results = self._validate_model_result(result)

            if not classification_results:
                logger.info(
                    "CLASSIFICATION_MODEL: Изображение %s обработано. Порог %.2f не превышен.",
                    frame.uuid,
                    self._threshold,
                )
                return PredictionResult(class_=CitrusFruit.UNKNOWN, confidence=0.0)

            top = classification_results[0]
            fruit = self.citrus_labels.get(top.class_name.lower(), CitrusFruit.UNKNOWN)

            logger.info(
                "CLASSIFICATION_MODEL: Изображение %s обработано. Класс: %s, вероятность=%.4f",
                frame.uuid,
                fruit.value,
                top.confidence,
            )
            return PredictionResult(class_=fruit, confidence=top.confidence)

        except Exception:
            logger.exception("CLASSIFICATION_MODEL: Ошибка при обработке изображения %s", frame.uuid)
            return PredictionResult(class_=CitrusFruit.UNKNOWN, confidence=0.0)