from django.db import models


class Prediction(models.Model):
    """History of predictions made through the web form."""
    inputs = models.JSONField()
    result = models.CharField(max_length=50)
    confidence = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.result} ({self.confidence:.0%}) @ {self.created_at:%Y-%m-%d %H:%M}"
