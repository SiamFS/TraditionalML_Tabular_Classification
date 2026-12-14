# Gradio app for the early warning model (Random Forest from the notebook)
import os
import itertools
import zipfile
import urllib.request
import joblib
import numpy as np
import pandas as pd
import gradio as gr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

basic_features = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures', 'famrel',
                  'freetime', 'goout', 'Dalc', 'Walc', 'health']
# School is not used, because the model should not depend on one school
categorical_features = ['sex', 'address', 'famsize', 'Pstatus', 'Mjob', 'Fjob', 'reason', 'guardian',
                        'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic']
all_features = basic_features + categorical_features
# These can be left empty in the app
optional_features = ['subject', 'G1', 'G2']


def load_data():
    # Download the dataset from UCI (only the first time)
    if not os.path.exists('data/student-mat.csv'):
        os.makedirs('data', exist_ok=True)
        urllib.request.urlretrieve('https://archive.ics.uci.edu/static/public/320/student+performance.zip', 'data/uci.zip')
        zipfile.ZipFile('data/uci.zip').extractall('data')
        zipfile.ZipFile('data/student.zip').extractall('data')
    math_df = pd.read_csv('data/student-mat.csv', sep=';')
    por_df = pd.read_csv('data/student-por.csv', sep=';')
    math_df['subject'] = 'math'
    por_df['subject'] = 'por'
    return pd.concat([math_df, por_df], ignore_index=True)


def find_student_id(df):
    # Same as the notebook: give one id to records of the same student
    id_cols = ['school', 'sex', 'age', 'address', 'famsize', 'Pstatus', 'Medu', 'Fedu',
               'Mjob', 'Fjob', 'reason', 'nursery', 'internet']
    answer_cols = id_cols + ['guardian', 'traveltime', 'studytime', 'schoolsup', 'famsup', 'activities', 'higher',
                             'romantic', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health']
    student_id = df.groupby(id_cols, sort=False).ngroup().values.copy()
    answers = df[answer_cols].astype(str).values
    for i in range(len(answers)):
        same_answers = (answers == answers[i]).sum(axis=1)
        for j in np.where(same_answers >= 26)[0]:
            student_id[student_id == student_id[j]] = student_id[i]
    return pd.factorize(student_id)[0]


def make_model(optional):
    number_cols = basic_features + [col for col in optional if col != 'subject']
    text_cols = categorical_features + [col for col in optional if col == 'subject']
    preprocess = ColumnTransformer([
        ('scaler', StandardScaler(), number_cols),
        ('encoder', OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False), text_cols),
    ])
    # With grades, every split checks 30% of the inputs, so G1 and G2 are not lost among the other inputs
    max_features = 0.3 if 'G1' in optional or 'G2' in optional else 'sqrt'
    # Settings from the tuning in the notebook
    rf_model = RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=10, max_features=max_features,
                                      class_weight='balanced', random_state=42)
    return Pipeline([('preprocess', preprocess), ('model', rf_model)])


merge_df = load_data()
merge_df['fail'] = (merge_df['G3'] < 10).astype(int)

# models.joblib has the trained models and the test students. Delete this file to train again
saved = joblib.load('models.joblib') if os.path.exists('models.joblib') else None
if saved:
    test_index = saved['test_index']
else:
    # Train on 80% of the students and keep 20% to test, so the models never see the test students
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_index, test_index = next(cv.split(merge_df, merge_df['fail'], find_student_id(merge_df)))
train_df = merge_df.drop(index=test_index)
test_df = merge_df.iloc[test_index].reset_index(drop=True)

# One model for every mix of optional inputs, for example no grades, only G1, or subject + G1 + G2
if saved:
    models = saved['models']
else:
    models = {}
    for size in range(len(optional_features) + 1):
        for optional in itertools.combinations(optional_features, size):
            models[optional] = make_model(optional)
            models[optional].fit(train_df[all_features + list(optional)], train_df['fail'])
    joblib.dump({'models': models, 'test_index': test_index}, 'models.joblib', compress=3)

# Average of 25 tests: (how many of 100 flagged students failed, how many of 100 not flagged students failed)
test_results = {
    (): (46, 14),
    ('subject',): (45, 12),
    ('G1',): (58, 3),
    ('G2',): (73, 3),
    ('subject', 'G1'): (59, 2),
    ('subject', 'G2'): (73, 3),
    ('G1', 'G2'): (72, 3),
    ('subject', 'G1', 'G2'): (73, 2),
}


def get_risk(df, optional):
    return models[optional].predict_proba(df[all_features + list(optional)])[:, 1]


# Every input: label and choices as (text on screen, value in the data)
yes_no = [('Yes', 'yes'), ('No', 'no')]
low_high = [('1 - very low', 1), ('2', 2), ('3', 3), ('4', 4), ('5 - very high', 5)]
education = [('None', 0), ('Primary (4th grade)', 1), ('5th to 9th grade', 2), ('Secondary', 3), ('Higher education', 4)]
jobs = [('Teacher', 'teacher'), ('Health care', 'health'), ('Civil services', 'services'),
        ('At home', 'at_home'), ('Other', 'other')]

grades = [('Not known yet', 'none')] + [(str(grade), grade) for grade in range(21)]

optional_inputs = {
    'subject': ('Subject', [('Not selected', 'none'), ('Maths', 'math'), ('Portuguese', 'por')]),
    'G1': ('First period grade (G1)', grades),
    'G2': ('Second period grade (G2)', grades),
}
main_inputs = {
    'failures': ('Past class failures', [('0', 0), ('1', 1), ('2', 2), ('3 or more', 3)]),
    'age': ('Age', [(str(age), age) for age in range(15, 23)]),
    'studytime': ('Weekly study time', [('Less than 2 hours', 1), ('2 to 5 hours', 2), ('5 to 10 hours', 3), ('More than 10 hours', 4)]),
    'goout': ('Going out with friends', low_high),
    'higher': ('Wants higher education', yes_no),
    'schoolsup': ('Extra school support', yes_no),
    'paid': ('Extra paid classes', yes_no),
}
family_inputs = {
    'Medu': ("Mother's education", education),
    'Fedu': ("Father's education", education),
    'Mjob': ("Mother's job", jobs),
    'Fjob': ("Father's job", jobs),
    'guardian': ('Guardian', [('Mother', 'mother'), ('Father', 'father'), ('Other', 'other')]),
    'famsize': ('Family size', [('3 or less', 'LE3'), ('More than 3', 'GT3')]),
    'Pstatus': ('Parents live', [('Together', 'T'), ('Apart', 'A')]),
    'famrel': ('Family relationship', [('1 - very bad', 1), ('2', 2), ('3', 3), ('4', 4), ('5 - excellent', 5)]),
    'famsup': ('Family helps with study', yes_no),
}
other_inputs = {
    'reason': ('Reason to choose school', [('Close to home', 'home'), ('Reputation', 'reputation'), ('Course', 'course'), ('Other', 'other')]),
    'sex': ('Sex', [('Female', 'F'), ('Male', 'M')]),
    'address': ('Home area', [('Urban', 'U'), ('Rural', 'R')]),
    'traveltime': ('Travel time to school', [('Less than 15 min', 1), ('15 to 30 min', 2), ('30 min to 1 hour', 3), ('More than 1 hour', 4)]),
    'freetime': ('Free time after school', low_high),
    'activities': ('Extra activities', yes_no),
    'nursery': ('Went to nursery school', yes_no),
    'internet': ('Internet at home', yes_no),
    'romantic': ('In a relationship', yes_no),
    'health': ('Health', [('1 - very bad', 1), ('2', 2), ('3', 3), ('4', 4), ('5 - very good', 5)]),
    'Dalc': ('Workday alcohol use', low_high),
    'Walc': ('Weekend alcohol use', low_high),
}
input_names = list(optional_inputs) + list(main_inputs) + list(family_inputs) + list(other_inputs)


def predict(real_student, *values):
    student = dict(zip(input_names, values))
    # Use the model that matches the optional inputs the user filled
    optional = tuple(name for name in optional_features if student[name] != 'none')
    score = get_risk(pd.DataFrame([student]), optional)[0]
    flagged = score >= 0.5
    flagged_failed, not_flagged_failed = test_results[optional]
    used = ' + '.join(optional) if optional else 'none'

    if flagged:
        result = f'## Flagged: may need support\nWhen tested on unseen students, about {flagged_failed} of 100 flagged students really failed.'
    else:
        result = f'## Not flagged\nWhen tested on unseen students, about {not_flagged_failed} of 100 students who were not flagged still failed.'
    result += (f'\n\nRisk score: **{score:.3f}** (flagged from 0.500). This is a score, not the chance of failing.'
               f'\n\nOptional inputs used: **{used}**')

    # Show the real grade only if this is a real student and the answers were not changed
    if real_student and all(real_student[name] == student[name] for name in all_features) \
            and all(real_student[name] == student[name] for name in optional):
        failed = real_student['G3'] < 10
        answer = 'correct' if failed == flagged else 'wrong'
        result += (f"\n\n### What really happened\nFinal grade: **{real_student['G3']} of 20** "
                   f"({'failed' if failed else 'passed'}). The model was **{answer}**.")
    return result


def load_real_student():
    # Pick one random student from the test data and fill the form. G1 and G2 stay empty at first
    row = test_df.sample(1).iloc[0]
    number_names = basic_features + ['G1', 'G2']
    real_student = {name: int(row[name]) if name in number_names else row[name] for name in input_names}
    real_student['G3'] = int(row['G3'])
    values = ['none' if name in ['G1', 'G2'] else real_student[name] for name in input_names]
    message = (f"Real student loaded. Click **Check student**.\n\nTheir grades were G1 = **{real_student['G1']}** and "
               f"G2 = **{real_student['G2']}**. Add them to see how the result changes.")
    return [real_student] + values + [message]


# The mixes shown in the All test students tab (all use subject)
shown_models = {
    'No grades': ('subject',),
    'With G1': ('subject', 'G1'),
    'With G1, G2': ('subject', 'G1', 'G2'),
}


def make_test_summary():
    text = (f"The models have never seen these **{len(test_df)} records**. {test_df['fail'].sum()} of them failed.\n\n"
            '| Model (with subject) | Failing students found | Correct flags | Accuracy |\n|---|---|---|---|\n')
    for model_name, optional in shown_models.items():
        flagged = get_risk(test_df, optional) >= 0.5
        failed = (test_df['fail'] == 1).values
        found = (failed & flagged).sum()
        text += (f'| {model_name} | {found} of {failed.sum()} ({found / failed.sum():.0%}) '
                 f'| {found} of {flagged.sum()} ({found / flagged.sum():.0%}) | {(failed == flagged).mean():.0%} |\n')
    return text


def make_test_table():
    table = pd.DataFrame({
        'Subject': test_df['subject'].map({'math': 'Maths', 'por': 'Portuguese'}),
        'Failures': test_df['failures'],
        'G1': test_df['G1'],
        'G2': test_df['G2'],
    })
    for model_name, optional in shown_models.items():
        table[model_name] = np.where(get_risk(test_df, optional) >= 0.5, 'Flagged', 'Not flagged')
    table['G3'] = test_df['G3']
    table['Result'] = np.where(test_df['fail'] == 1, 'Failed', 'Passed')
    return table.sort_values('G3')


def make_dropdowns(inputs):
    # The most common answer in the data is the default, optional inputs start empty
    dropdowns = []
    for name, (label, choices) in inputs.items():
        if name in optional_features:
            default = 'none'
        elif name in basic_features:
            default = int(train_df[name].mode()[0])
        else:
            default = train_df[name].mode()[0]
        dropdowns.append(gr.Dropdown(choices, value=default, label=label, filterable=False, min_width=180))
    return dropdowns


with gr.Blocks(title='Student Early Warning') as demo:
    gr.Markdown('# Student Early Warning\n'
                'Find students who may fail (final grade below 10 of 20) before any grades exist. '
                'If you already know G1 or G2, add them for a better result. '
                'It can help choose who to check first, but should not decide alone.')
    real_student = gr.State()
    with gr.Tab('Check one student'):
        with gr.Row():
            with gr.Column(scale=2):
                with gr.Accordion('Optional (leave empty if not known)', open=True):
                    with gr.Row():
                        dropdowns = make_dropdowns(optional_inputs)
                with gr.Accordion('Main', open=True):
                    with gr.Row():
                        dropdowns += make_dropdowns(main_inputs)
                with gr.Accordion('Family', open=True):
                    with gr.Row():
                        dropdowns += make_dropdowns(family_inputs)
                with gr.Accordion('School and personal life', open=True):
                    with gr.Row():
                        dropdowns += make_dropdowns(other_inputs)
            with gr.Column(scale=1):
                load_button = gr.Button('Load a real student')
                check_button = gr.Button('Check student', variant='primary')
                output = gr.Markdown()
    with gr.Tab('All test students'):
        gr.Markdown(make_test_summary())
        gr.Dataframe(make_test_table(), interactive=False)
    gr.Markdown('Trained only on Maths and Portuguese students from two schools in Portugal. '
                'It is not tested on other subjects or schools. '
                'Data: UCI Student Performance (Cortez and Silva, 2008), CC BY 4.0.')
    load_button.click(load_real_student, outputs=[real_student] + dropdowns + [output])
    check_button.click(predict, inputs=[real_student] + dropdowns, outputs=output)

if __name__ == '__main__':
    demo.launch()
