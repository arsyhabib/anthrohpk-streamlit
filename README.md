---
title: AnthroHPK – WHO & Permenkes Growth Calculator (Streamlit)
sdk: streamlit
app_file: streamlit_app.py
python_version: "3.10"
---

# AnthroHPK (Streamlit)

This repository hosts **AnthroHPK**, a comprehensive growth calculator for
children aged 0–60 months implemented with Streamlit. The app computes WHO
z‑scores (weight‑for‑age, height‑for‑age, weight‑for‑length, BMI‑for‑age, and
head circumference‑for‑age) and interprets them according to both the World
Health Organization (WHO) Child Growth Standards and Indonesia’s Permenkes
No. 2/2020. It also plots smooth growth curves that closely follow the
official charts using shape‑preserving interpolation.

## Running locally

Make sure you have Python 3.10 or later installed. Install dependencies
and launch the app with:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The user interface will open in your browser at <http://localhost:8501>.

## Deploying on Streamlit Community Cloud

Point the Streamlit Community Cloud deployment to `streamlit_app.py` in this
repository. The `requirements.txt` and `runtime.txt` files ensure the
environment is configured correctly. No additional configuration is needed.

## Notes

This code is adapted from a Gradio implementation of AnthroHPK. The core
calculation logic remains the same, but the user interface has been ported
to Streamlit for deployment on Streamlit Community Cloud.