# Developer Layoff Anxiety Prediction - (Regression)

A machine learning project that predicts a developer's **layoff anxiety score (1 to 10)** from 47 survey features, with a Streamlit app to explore the predictions.

**Live app:** https://ayushi-layoff-anxiety.streamlit.app/#developer-layoff-anxiety-prediction-regression

## Results

| Model | Test R² | Test RMSE | CV R² (5-fold) |

| Mean baseline | 0.000 | 1.569 | n/a |
| Random Forest | 0.665 | 0.908 | 0.648 ± 0.016 |
| **Linear Regression** | **0.705** | **0.852** | **0.686 ± 0.018** |

On 1,000 unseen test rows, Linear Regression had:

- Mean error of 0.017 (no systematic bias)
- Average miss of 0.68 points
- 75.6% of predictions within 1 point of the real score

Linear Regression beat Random Forest. The strongest signals are mostly linear and many other features are close to noise, so the forest overfits more.

## Dataset

5,000 developer survey responses (`indian_developer_burnout_2026.csv`) covering demographics, job details, work habits, mental-health scores and job-security measures.

## Method

1. **Cleaning:** filled missing numeric values with the median and categorical values with the mode. `linkedin_job_search_activity` (909 missing) was filled with `"None"`, since a gap most likely means no job-search activity.
2. **Leakage check:** dropped `developer_id` and `high_layoff_risk`, which looked derived from the target.
3. **Split:** 80% train (4,000 rows), 20% test (1,000 rows).
4. **Pipeline:** one-hot encoding of categorical columns inside a scikit-learn `Pipeline`, so the encoder learns only from training data.
5. **Models:** mean baseline, Linear Regression, Random Forest, then 5-fold cross-validation on the two real models.
6. **Evaluation:** R², RMSE, mean error, average miss, and share of predictions within 1 point.

### Strongest correlations with layoff anxiety

| Feature | Correlation |
|---|---|
| job_security_confidence | -0.70 |
| ai_replacement_fear_score | 0.53 |
| anxiety_score | 0.39 |
| stress_level | 0.29 |
| burnout_score | 0.27 |

## Streamlit app

Three tabs:

- **Predict:** sliders for the 8 strongest features give a live prediction. The other 39 features stay at their median or most common value.
- **Actual vs predicted:** scatter plot and error metrics on the test set.
- **Model comparison:** baseline vs Random Forest vs Linear Regression.

## Project structure

```
├── app.py                         Streamlit app
├── layoff_anxiety.ipynb           Analysis and modelling notebook
├── model.pkl                      Trained Linear Regression pipeline
├── meta.json                      Default feature values and slider ranges
├── results.csv                    Actual vs predicted values (test set)
├── indian_developer_burnout_2026.csv   Dataset
└── requirements.txt
```

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Windows, if `pip` or `streamlit` isn't recognised, use `py -m pip install -r requirements.txt` and `py -m streamlit run app.py`.

## Limitations

- The model pulls extreme scores toward the middle, under-predicting very high anxiety and over-predicting very low anxiety.
- The results show associations in survey data, not causes.
- App predictions change only 8 features, so they won't exactly match the full 47-feature model for a real person.

## Tech stack

Python, pandas, NumPy, scikit-learn, seaborn, Matplotlib, Streamlit
