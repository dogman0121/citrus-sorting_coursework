from rest_framework import serializers


class ClassifyImageInputSerializer(serializers.Serializer):
    image = serializers.ImageField(required=True)


class ClassifyImageOutputSerializer(serializers.Serializer):
    uuid = serializers.UUIDField()
    fruit = serializers.CharField()
    confidence = serializers.FloatField()