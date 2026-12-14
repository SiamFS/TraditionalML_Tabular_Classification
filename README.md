# Student Performance Prediction

Can we find students who may fail **before any grades exist**? This project compares 6 classical ML models on student data, builds an early warning model, and checks it against simple rules to see where ML really helps.

**[Try the live app on Hugging Face](https://huggingface.co/spaces/SiamFS/student-early-warning)** (if it is asleep, it needs a moment to start)

[![Gradio app: check one student](images/app.png)](https://huggingface.co/spaces/SiamFS/student-early-warning)

## Main results

- **Early warning:** without any grades, a tuned Random Forest finds **62%** of failing students, and 45% of its flags are correct. Once the first period grade is known, it finds **89%**.
- **Grade prediction:** the best models reach 0.89 accuracy and 0.84 macro F1, but just copying the second period grade does the same. High accuracy here does not mean the model learned much.
- **Fewer inputs:** 7 simple inputs work as well as all of them.
- **Fair testing:** the same student is never in both train and test, and every score is an average of 25 tests.

## Dataset

[UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance): background, study habits and grades of students from two Portuguese secondary schools, in Maths (395 records) and Portuguese (649 records).

- 1,044 records from about 656 students, with no missing values.
- Final grade `G3` is from 0 to 20. `G1` and `G2` are the first and second period grades.
- 230 records (22%) are fails, with `G3` below 10.

![Who fails: by past failures and by subject](images/who_fails.png)

Students with past failures fail much more often, and more students fail Maths than Portuguese. These are also the two most important features for the model.

## How it works

```mermaid
flowchart LR
    A[Maths and Portuguese data] --> B[Find the same student in both files]
    B --> C[Split by student]
    C --> D[Scale and encode<br/>fit on train only]
    D --> E[Tune and train models]
    E --> F[Test on unseen students]
    F --> G[Compare with simple rules]
    F -. repeat 25 times .-> C
```

- **No student in both train and test.** Many students are in both files. They are matched by their answers, and the data is split by student.
- **No preprocessing leakage.** Scaling, one-hot encoding and PCA are fit on training data only.
- **Repeated cross-validation.** 5 folds repeated 5 times with different splits.
- **Models:** Decision Tree, SGD, SVM, Random Forest, Naive Bayes and Gradient Boosting. All except Naive Bayes use balanced class weights.
- **Tuning:** grid search inside each training fold, so the test data is never used to pick settings.
- **Absences are not used for early warning.** They add up during the year, and all 53 students with a final grade of 0 have 0 absences, which gives the answer away.
- **School is not used for early warning,** because the model should not depend on one school.

## Results

### Part 1: Compare models

Target: final grade as low 0-6 (81 records), mid 7-13 (669) or high 14-20 (294). All features, including `G1` and `G2`, without PCA:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Copy `G2` (no model) | 0.90 | 0.84 |
| Gradient Boosting | 0.89 | 0.84 |
| Random Forest | 0.89 | 0.84 |
| Decision Tree | 0.85 | 0.78 |
| SVM | 0.83 | 0.76 |
| SGD | 0.83 | 0.76 |
| Naive Bayes | 0.65 | 0.62 |

![Macro F1 of all models](images/model_comparison.png)

- The best models only match copying `G2`, so most of the score comes from that one feature.
- Without `G1`, `G2` and absences, the best macro F1 drops to 0.48.
- PCA clearly helps only Naive Bayes.

### Part 2: Early warning

Target: fail, `G3` below 10. No `G1`, `G2`, absences or school. Recall is the share of failing students found. Precision is the share of flags that are correct.

| Model | Recall | Precision | F1 |
|---|---|---|---|
| **Random Forest (tuned)** | 0.62 | 0.45 | 0.52 |
| SVM (default) | 0.69 | 0.41 | 0.52 |
| Gradient Boosting (tuned) | 0.66 | 0.41 | 0.51 |
| Simple rule: Maths or past failure | 0.78 | 0.36 | 0.49 |
| Random Forest (default) | 0.43 | 0.52 | 0.47 |

![Recall and precision before and after tuning](images/early_warning_tuning.png)

- Tuned Random Forest and default SVM have almost the same F1. I use Random Forest because more of its flags are correct.
- Tuning raises Random Forest recall from 0.43 to 0.62.
- The model is a little better than the simple rule. When both flag the same number of students, the model finds 80% of failing students and the rule finds 78%.
- Accuracy is 0.75, but always guessing "pass" gets 0.78 and finds no failing students. That is why I look at recall and precision.

<p align="center">
  <img src="images/confusion_final_model.png" alt="Confusion matrix of the tuned Random Forest" width="42%">
  <img src="images/early_warning_drivers.png" alt="Most important features" width="56%">
</p>

In one full round of tests, the model finds 140 of 230 failing students and gives 167 false alarms. Past failures and subject are the most important features.

### Part 3: Fewer inputs

The same tuned Random Forest with all inputs or only 7: past failures, age, study time, going out, wants higher education, school support and paid classes.

| Inputs | Recall | Precision | F1 |
|---|---|---|---|
| All inputs + subject (Part 2) | 0.62 | 0.45 | 0.52 |
| All inputs | 0.53 | 0.46 | 0.49 |
| 7 inputs + subject | 0.67 | 0.44 | 0.53 |
| 7 inputs | 0.57 | 0.48 | 0.52 |

- 7 inputs work as well as all inputs, so the other inputs add very little.
- Subject helps find more failing students, with more false alarms. Among 361 students who took both subjects, 32% failed Maths and 8% failed Portuguese.

### When grades are known

![Model and simple rules, with and without grades](images/with_grades_early_warning.png)

The simple rules are: Maths or past failure (no grades), `G1` below 10, and `G2` below 10. Grades help a lot, but the simple rules then score about the same as the model (F1 0.72 and 0.73 with `G1`, 0.82 and 0.81 with `G2`). So the model is most useful before the grades exist.

## Limitations

- Without grades, more than half of the flags are wrong, so the model can help teachers choose who to check first, but should not decide alone.
- The data is from two schools and two subjects only.
- The 7 inputs were picked after seeing results on the same data, so their scores can be a little too good.
- There is no student ID in the data, so matching students between the two files is approximate.

## How to run

```bash
git clone https://github.com/SiamFS/TraditionalML_Tabular_Classification.git
cd TraditionalML_Tabular_Classification
pip install -r requirements.txt
```

**Notebook:** the first run downloads the dataset into `data/`. The full notebook takes about 10 minutes.

```bash
jupyter notebook TraditionalML_tabular_classification.ipynb
```

**App:** use the [live app](https://huggingface.co/spaces/SiamFS/student-early-warning), or run it on your computer and open http://127.0.0.1:7860.

```bash
python app.py
```

- Click **Load a real student** to test a student the models have never seen, or fill in the details yourself.
- Subject, `G1` and `G2` are optional. The app uses a separate model for each mix of optional inputs.
- The first run trains the models and saves them in `models.joblib`.
- The **All test students** tab compares every test prediction with the real grade.

![Gradio app: all test students](images/app_test_students.png)

## Files

| File | What it is |
|---|---|
| `TraditionalML_tabular_classification.ipynb` | Data checks, model comparison, tuning and results |
| `app.py` | Gradio app for early warning |
| `images/` | Plots from the notebook and the app screenshots |
| `requirements.txt` | Python packages |

The [Kaggle copy](https://www.kaggle.com/datasets/whenamancodes/student-performance) of this dataset repeats four rows, so this project uses the UCI files.

## Citation

P. Cortez and A. M. G. Silva, "Using Data Mining to Predict Secondary School Student Performance", Proc. 5th Future Business Technology Conference (FUBUTEC), 2008. Dataset DOI: [10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T), licensed under CC BY 4.0.
