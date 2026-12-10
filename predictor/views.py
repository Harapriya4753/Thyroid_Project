from django.shortcuts import render

from .forms import PredictionForm
from .ml import pipeline
from .models import Prediction


def dashboard(request):
    charts, stats = pipeline.dashboard_data()
    return render(request, "predictor/dashboard.html", {"charts": charts, "stats": stats})


def predict(request):
    form = PredictionForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        values = form.cleaned_data
        label, probs = pipeline.predict(values)
        Prediction.objects.create(inputs=values, result=label, confidence=probs[label])
        return render(request, "predictor/result.html", {
            "label": label,
            "confidence": probs[label],
            "probs": probs,
            "inputs": values,
        })
    return render(request, "predictor/predict.html", {"form": form})


def model_info(request):
    m = pipeline.get_metrics()
    classes = [
        {"name": k, "precision": v["precision"], "recall": v["recall"], "f1": v["f1-score"], "support": v["support"]}
        for k, v in m["report"].items()
        if isinstance(v, dict)  # skips the scalar 'accuracy' entry; keeps per-class and averages
    ]
    return render(request, "predictor/model.html", {"metrics": m, "classes": classes})


def history(request):
    return render(request, "predictor/history.html", {"predictions": Prediction.objects.all()[:50]})
