import sys
import os
from django.apps import AppConfig

class MlConfig(AppConfig):
    name = 'ml'
    default_auto_field = "django.db.models.BigAutoField"

    def ready(self):
        ignored_commands = {"makemigrations", "migrate", "collectstatic", "test", "shell"}
        if any(cmd in sys.argv for cmd in ignored_commands):
            return

        if "runserver" in sys.argv and os.environ.get("RUN_MAIN") != "true":
            return

        # Просто вызываем функцию: она создаст модель и положит её в @lru_cache
        from .services import get_classifier
        get_classifier()