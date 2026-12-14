# Student Performance Prediction

[![Test and deploy](https://github.com/SiamFS/TraditionalML_Tabular_Classification/actions/workflows/deploy.yml/badge.svg)](https://github.com/SiamFS/TraditionalML_Tabular_Classification/actions/workflows/deploy.yml)

Can we find students who may fail **before any grades exist**? This project compares 6 classical ML models on student data, builds an early warning model, and checks it against simple rules to see where ML really helps.

**[Try the live app on Hugging Face](https://huggingface.co/spaces/SiamFS/student-early-warning)** (if it is asleep, it needs a moment to start). It is a demo: the model learned only from two schools in Portugal.

[![Gradio app: check one student](images/app.png)](https://huggingface.co/spaces/SiamFS/student-early-warning)

## Main results

- **Early warning:** without any grades, a tuned Random Forest finds **62%** of failing students, and 45% of its flags are correct. Once the first period grade is known, it finds **89%**.
- **Grade prediction:** the best models reach 0.89 accuracy and 0.84 macro F1, but just copying the second period grade does the same. High accuracy here does not mean the model learned much.
- **Fewer inputs:** 7 simple inputs work as well as all 28. The app asks for these 7 and 3 about the family (guardian, mother's and father's education). I tested each of the other inputs against random columns [before choosing](#which-inputs-the-app-asks-for).
- **Compared with a simple rule:** the model looks slightly better without grades (F1 0.52 and 0.49) and the same with them. The evidence that it is better is weak.
- **New school:** trained on one school and tested on the other, the model still works if it has the first period grade (F1 0.69 to 0.78). Without it, the result is weaker (0.42 to 0.60).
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

- **Supervised learning.** The models learn from past students whose final grade is known. The task is classification: grade group in Part 1, and pass or fail in Parts 2 and 3.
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
- The model looks slightly better than the simple rule, but the evidence is weak (see [below](#is-the-model-better-than-the-simple-rule)). When both flag the same number of students, the model finds 80% of failing students and the rule finds 78%.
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

- 7 inputs work as well as all inputs, so the app starts from these 7 ([see which inputs were added](#which-inputs-the-app-asks-for)).
- Subject helps find more failing students, with more false alarms. Among 361 students who took both subjects, 32% failed Maths and 8% failed Portuguese.

### When grades are known

![Model and simple rules, with and without grades](images/with_grades_early_warning.png)

The simple rules are: Maths or past failure (no grades), `G1` below 10, and `G2` below 10. Grades help a lot, but the simple rules then score about the same as the model (F1 0.72 and 0.73 with `G1`, 0.82 and 0.81 with `G2`). So the model is most useful before the grades exist.

### Which inputs the app asks for

The data has 28 inputs that can be used. The app starts from the 7 above, and I tested the other 21 to see which ones are worth asking. All app tests use the same fixed settings, and every score is the average of 25 tests.

![Every other input alone, and added to the 7 inputs](images/other_inputs.png)

- **Alone:** father's education, mother's education and guardian are the best three of the 21 (ROC AUC 0.55 to 0.58, where 0.50 is guessing). 12 random columns that know nothing about the students reach up to 0.53. Family size, family relationship and internet are about the same as random.
- **Added to the 7 inputs:** no input changes the average F1 by more than 0.004, and random columns change it by up to 0.002.
- **Decision:** the app uses 10 inputs, the 7 simple ones and these 3 about the family. They are linked to failing and easy to answer, **but they do not make the result more accurate.**

| Inputs | F1, no optional inputs | F1 with subject | F1 with `G1` | F1 with both |
|---|---|---|---|---|
| 7 inputs | 0.519 | 0.535 | 0.714 | 0.729 |
| **7 + guardian, mother's and father's education (used in the app)** | **0.521** | **0.524** | **0.710** | **0.728** |
| 7 + 6 family inputs (also family size, family relationship and internet) | 0.515 | 0.519 | 0.710 | 0.728 |
| 7 + all 21 inputs | 0.508 | 0.512 | 0.707 | 0.728 |

One earlier grade (`G1`) helps much more than any other input: F1 goes from 0.52 to 0.71. That is why the app asks for an earlier mark first.

<details>
<summary><b>Results for all 21 inputs</b></summary>

| Input | Alone (ROC AUC) | Average change in F1 when added | In the app |
|---|---|---|---|
| Father's education | 0.580 | -0.003 | **Yes** |
| Mother's education | 0.575 | -0.003 | **Yes** |
| Guardian | 0.552 | +0.001 | **Yes** |
| Alcohol on school days | 0.546 | -0.002 | No |
| Why this school | 0.546 | +0.001 | No |
| In a relationship | 0.545 | -0.001 | No |
| Home area | 0.540 | -0.001 | No |
| Mother's job | 0.534 | +0.001 | No |
| Alcohol on weekends | 0.531 | -0.002 | No |
| Internet | 0.529 | -0.002 | No |
| Family relationship | 0.528 | -0.002 | No |
| Family size | 0.526 | -0.002 | No |
| Father's job | 0.517 | -0.002 | No |
| Activities | 0.516 | 0.000 | No |
| Free time | 0.511 | -0.002 | No |
| Parents together | 0.505 | 0.000 | No |
| Sex | 0.493 | 0.000 | No |
| Travel time | 0.482 | 0.000 | No |
| Nursery school | 0.481 | -0.001 | No |
| Health | 0.480 | -0.004 | No |
| Family help | 0.478 | -0.001 | No |

</details>

- **Why family adds so little:** when the mother studied only to 4th grade, 31% of the students failed, and with higher education 15%. But 32% and 6% of the same students had already failed a class before, so past failures already give the model most of this information.
- **Private questions are not asked.** Alcohol and relationship are a little better than random alone, but they do not help the model.
- Past failures are the most important of the 7 inputs. Age, study time, going out and school support change F1 very little. I keep them because the 7 were tested together and are quick to answer.

### Check the app model

The app has a separate model for each mix of the optional inputs. Average of 25 tests with the 10 inputs:

| Optional inputs | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|
| None | 0.57 | 0.49 | 0.52 | 0.77 |
| Subject | 0.70 | 0.42 | 0.52 | 0.72 |
| `G1` | 0.91 | 0.59 | 0.71 | 0.84 |
| Subject + `G1` | 0.93 | 0.60 | 0.73 | 0.85 |

The **All test students** tab in the app shows one group of 210 records, so its numbers are a little different. For example, with subject and `G1`, 51% of its warnings are correct, and the average of 25 tests is 60%. The 89% at the top is from the model with all inputs, tuned again in every test.

### Test on a new school

The tests above use students from both schools in train and test. Here the model trains on one school and is tested on the other. All numbers are F1 for failing students.

| Test school | Optional inputs | New school | Trained on both | Simple rule |
|---|---|---|---|---|
| GP (772 records) | None | 0.42 | 0.47 | 0.44 |
| GP | Subject | 0.42 | 0.50 | 0.44 |
| GP | `G1` | 0.69 | 0.68 | 0.69 |
| GP | Subject + `G1` | 0.69 | 0.70 | 0.69 |
| MS (272 records) | None | 0.60 | 0.61 | 0.58 |
| MS | Subject | 0.52 | 0.59 | 0.58 |
| MS | `G1` | 0.69 | 0.76 | 0.78 |
| MS | Subject + `G1` | 0.78 | 0.77 | 0.78 |

The simple rule is `G1` below 10 when `G1` is used, and any past failure when it is not.

- With `G1`, the model works on a new school, but the simple rule is about as good or better.
- Without `G1`, the result depends on the school. Subject does not carry over well.
- The 3 family inputs have a cost here: without `G1` and subject, F1 on GP is 0.42 with them and 0.46 without them. With `G1` there is almost no difference.
- When testing on GP, the model has only 272 records to learn from, so part of the drop can come from less data.

### Girls and boys

The app does not ask for sex, but I checked if it works equally well for both.

| Optional inputs | Failing girls found | Failing boys found | Passing girls flagged | Passing boys flagged |
|---|---|---|---|---|
| None | 52% | 62% | 17% | 17% |
| Subject | 71% | 69% | 27% | 28% |
| `G1` | 91% | 90% | 18% | 19% |
| Subject + `G1` | 94% | 92% | 17% | 19% |

With `G1` or subject the results are about equal. Without both, the model finds fewer failing girls than boys.

### Is the model better than the simple rule?

I picked students again at random 1,000 times (bootstrap) to see how sure the F1 difference is.

| Model | F1 model | F1 simple rule | 95% range of the difference |
|---|---|---|---|
| Part 2 model (all inputs + subject) | 0.517 | 0.494 | -0.013 to 0.060 |
| App model with subject | 0.525 | 0.494 | 0.002 to 0.061 |
| App model with subject + `G1` | 0.727 | 0.726 | -0.024 to 0.028 |

Two of the three ranges include 0, and the other one starts only just above it. Its inputs were also picked on this same data. So the model looks slightly better without `G1`, but the evidence is weak, and with `G1` it is about the same as the rule.

## Limitations

- Without grades, more than half of the flags are wrong, so the model can help teachers choose who to check first, but should not decide alone.
- The data is from two schools in Portugal and two subjects only. It is not tested in any other country, so the app result is only a guide for other students.
- The app changes marks from other systems to 0-20 by matching the pass mark to 10. This is a simple rule and is not tested on real marks from other systems. A wrong pass mark can change the result.
- Only 14 records are from students aged 20 to 22, so the app shows a note for this age.
- Without `G1` and subject, the model finds fewer failing girls than boys.
- The 3 family inputs do not make the model more accurate, and without `G1` they made the result a little worse on one new school.
- The app inputs were picked after seeing results on the same data, so their scores can be a little too good.
- There is no student ID in the data, so matching students between the two files is approximate.

## How to run

```bash
git clone https://github.com/SiamFS/TraditionalML_Tabular_Classification.git
cd TraditionalML_Tabular_Classification
pip install -r requirements.txt
```

**Notebook:** the first run downloads the dataset into `data/`. The full notebook takes about 15 minutes.

```bash
jupyter notebook TraditionalML_tabular_classification.ipynb
```

**App:** use the [live app](https://huggingface.co/spaces/SiamFS/student-early-warning), or run it on your computer and open http://127.0.0.1:7860.

```bash
python app.py
```

- Fill in the form, or click **Load a real student** to test a student the models have never seen.
- **Earlier mark (optional, but helps most):** type any mark with its total and pass mark, for example 55 of 100 with pass mark 33. The app changes it to the 0-20 scale of the data (here 13) and uses it as `G1`. A failing mark always stays a failing mark. If there is no mark, tick **I don't have a mark yet**.
- **Subject (optional):** Maths or Portuguese. For any other subject it is not used.
- The app uses a separate model for each mix of optional inputs.
- **Wrong input:** negative numbers cannot be typed, and empty boxes and impossible numbers get a clear message. Ages outside 15 to 22 get no result, because the data has no such students.
- The first run trains the models and saves them in `models.joblib`.
- The **All test students** tab compares every test prediction with the real grade.

![Gradio app: all test students](images/app_test_students.png)

## Tests and deploy

```mermaid
flowchart LR
    A[Push to main] --> B[Train the 4 models]
    B --> C[Run the tests]
    C -- pass --> D[Update the live app]
    C -- fail --> E[Live app stays the same]
```

GitHub Actions runs this on every push to main. The tests check wrong inputs, the mark conversion, that no student is in both train and test, and that the models still find most failing students.

To run the tests on your computer:

```bash
pip install pytest
python -m pytest
```

## Files

| File | What it is |
|---|---|
| `TraditionalML_tabular_classification.ipynb` | Data checks, model comparison, tuning and results |
| `app.py` | Gradio app for early warning |
| `tests/` | Tests for the app and the models |
| `huggingface/` | Files for the live app and the script that updates it |
| `.github/workflows/` | Runs the tests and updates the live app |
| `images/` | Plots from the notebook and the app screenshots |
| `requirements.txt` | Python packages |

The [Kaggle copy](https://www.kaggle.com/datasets/whenamancodes/student-performance) of this dataset repeats four rows, so this project uses the UCI files.

## Citation

P. Cortez and A. M. G. Silva, "Using Data Mining to Predict Secondary School Student Performance", Proc. 5th Future Business Technology Conference (FUBUTEC), 2008. Dataset DOI: [10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T), licensed under CC BY 4.0.
