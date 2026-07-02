# Housing Price Model Comparison

Sammenligning af tre regressionsmodeller til at forudsige boligpriser, med efterfølgende SHAP-analyse af den bedste model.

## Dataset

[California Housing](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset) fra `sklearn.datasets.fetch_california_housing`.

- 20.640 observationer, 8 numeriske features (bl.a. `MedInc`, `HouseAge`, `AveRooms`, `Latitude`, `Longitude`)
- Target: median boligpris pr. distrikt (i $100.000)
- 80/20 train/test-split (`random_state=42`)

## Modeller

Hver model køres i en pipeline med `StandardScaler`, og hyperparametre tunes med `GridSearchCV` (5-fold CV) hvor relevant:

| Model | Hyperparametre |
|---|---|
| XGBoost (`XGBRegressor`) | `n_estimators`: [50, 100] |
| Random Forest (`RandomForestRegressor`) | `n_estimators`: [50, 100] |
| Linear Regression | ingen tuning |

Modellerne evalueres på testsættet med R², RMSE og MAE. Resultaterne gemmes i `results.csv`, og den bedst performende model (højeste R²) gemmes som `model.pkl`.

## SHAP-analyse

Den bedste model forklares med [SHAP](https://shap.readthedocs.io/), som viser hvilke features der driver forudsigelserne:

- `shap_summary.png` – overordnet feature-betydning og -retning på tværs af testsættet
- `shap_bar.png` – gennemsnitlig feature-betydning (rangeret)
- `shap_waterfall.png` – forklaring af en enkelt forudsigelse

![SHAP summary plot](shap_summary.png)

## Kør selv

```bash
pip install -r requirements.txt
python housing_price_model_comparison.py
```

Genererer `results.csv`, `model.pkl` samt de tre SHAP-plots.
