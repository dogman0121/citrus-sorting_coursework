from django.urls import path

from .views import CitrusClassificationView

urlpatterns = [
    path('/classify', CitrusClassificationView.as_view(), name="classify-citrus")
]