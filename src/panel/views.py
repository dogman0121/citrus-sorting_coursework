from django.shortcuts import render
from django.http import HttpResponse
from drf_spectacular.utils import extend_schema
from rest_framework.views import APIView
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView
from uuid import uuid4
from PIL import Image
from contextlib import closing

from .serializers import ClassifyImageInputSerializer, ClassifyImageOutputSerializer

from ml.dto import Img
from ml.services import classify_citrus

class CitrusClassificationView(APIView):
    @extend_schema(
        summary="Классификация изображения цитрусового",
        description="Принимает изображение фрукта и возвращает предсказанный класс и уверенность модели.",
        request=ClassifyImageInputSerializer,
        responses={200: ClassifyImageOutputSerializer},
        tags=["Classification"],
    )
    def post(self, request: Request) -> Response:
        input_serializer = ClassifyImageInputSerializer(data=request.data)
        input_serializer.is_valid(raise_exception=True)

        uploaded_file = input_serializer.validated_data["image"]

        with closing(Image.open(uploaded_file)) as img:
            pil_image = img.convert("RGB")

            frame_uuid = str(uuid4())
            prediction = classify_citrus(Img(uuid=frame_uuid, image=pil_image))

            output_serializer = ClassifyImageOutputSerializer(
                {
                    "uuid": frame_uuid,
                    "fruit": prediction.class_.value,
                    "confidence": round(prediction.confidence, 4),
                }
            )

        return Response(output_serializer.data, status=status.HTTP_200_OK)