from django import forms

from .ml import pipeline


class PredictionForm(forms.Form):
    Age = forms.IntegerField(min_value=1, max_value=120, label="Age")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        labels = {"Hx Radiothreapy": "History of radiotherapy", "Hx Smoking": "History of smoking",
                  "Recurred": "Cancer recurred"}
        for col, opts in pipeline.choices().items():
            self.fields[col] = forms.ChoiceField(
                label=labels.get(col, col),
                choices=[(o, o) for o in opts],
            )
