---
title: Student Early Warning
emoji: 🎓
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12.12"
app_file: app.py
pinned: false
short_description: Find students who may fail before any grades exist
---

# Student Early Warning

Fill in a short form to check if a student may fail at the end of the year (final grade below 10 of 20). An earlier mark is optional, but it helps the result most.

- **Model:** Random Forest with 10 inputs, one model for each mix of the two optional inputs (subject and earlier mark). The trained models are in `models.joblib`.
- **Without a mark:** finds about 57% of failing students, and about 49% of its warnings are correct. This is only a weak guess.
- **With subject and an earlier mark:** finds about 93%, and about 60% of its warnings are correct (average of 25 tests on unseen students).
- **Limits:** trained on Maths and Portuguese students aged 15 to 22 from two schools in Portugal. It can help choose who to check first, but should not decide alone.

Code, notebook and full results: [GitHub](https://github.com/SiamFS/TraditionalML_Tabular_Classification)

Data: [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance), P. Cortez and A. M. G. Silva (2008), CC BY 4.0.
