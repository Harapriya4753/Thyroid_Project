# Thyroid Cancer Response Predictor (Django)

Django version of `thyroid.ipynb`: the notebook's EDA charts and Decision Tree model, served as a web app.

## Run
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python manage.py migrate
python manage.py train_model      # optional: trains automatically on first prediction
python manage.py runserver
```
Open live 
(https://thyroid-project-1-3988.onrender.com/)

## Pages
| URL | What it does |
|---|---|
| `/` | Dashboard: the notebook's visualizations as interactive charts |
| `/predict/` | Form -> predicted `Response` with class probabilities |
| `/model/` | Accuracy and classification report |
| `/history/` | Saved predictions (also in `/admin/`) |

## Layout
- `predictor/ml/pipeline.py` – training/inference (same split, seed and model as the notebook)
- `predictor/views.py`, `forms.py`, `models.py` – web layer
- `data/Thyroid_Diff.csv` – dataset
