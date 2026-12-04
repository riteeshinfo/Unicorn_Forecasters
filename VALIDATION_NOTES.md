# New-startup input and model validation

The New Startup form now accepts raw USD for first-round funding and follow-on funding, converts each with `numpy.log1p`, derives the known flags automatically, and checks follow-on round counts (0–4), investor breadth, hub density, and company age. The original Random Forest/SHAP remains separate from the Champion ensemble; they predict differently and should not be labeled as interchangeable.

## Reproducible local comparison

With the supplied saved models, the following synthetic examples were scored (other fixed inputs: hub density 2.5, USA/hub true, founder prior exit true, age 3, early investor breadth 3, seed true, follow-on funding $100,000):

| Sector | First-round USD | Follow-on rounds | US23 RF exit estimate | Champion exit likelihood |
|---|---:|---:|---:|---:|
| analytics | 3,000,000 | 0 | 7.591% | 7.6% |
| analytics | 100,000 | 1 | 7.764% | 8.3% |
| software | 10,000,000 | 4 | 7.807% | 8.4% |

These tests establish that input changes can change both models' outputs. They do NOT establish out-of-sample predictive correctness or calibration. These models were trained using scikit-learn 1.6.1; using other versions may produce warnings and requires revalidation. Historical source features must use the original training definitions and cutoff.

Run `streamlit run app.py` from this folder. The user should click the scoring button after changing form fields. Neo4j requires separate credentials.
