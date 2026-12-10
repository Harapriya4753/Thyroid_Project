from django.urls import path

from . import views

app_name = "predictor"
urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("predict/", views.predict, name="predict"),
    path("model/", views.model_info, name="model"),
    path("history/", views.history, name="history"),
]
