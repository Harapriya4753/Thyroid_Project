from django.core.management.base import BaseCommand

from predictor.ml import pipeline


class Command(BaseCommand):
    help = "Train the decision tree on data/Thyroid_Diff.csv and save it to predictor/ml/model.joblib"

    def handle(self, *args, **opts):
        m = pipeline.train()
        self.stdout.write(self.style.SUCCESS(
            f"Trained on {m['train_rows']} rows, tested on {m['test_rows']}. Accuracy: {m['accuracy']:.4f}"))
