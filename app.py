# Gradio app for the early warning model (Random Forest from the notebook)
import os
import math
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

# 7 simple inputs and 3 about the family (Medu and Fedu are mother's and father's education).
# The notebook shows that the other inputs do not make the model better
basic_features = ['failures', 'age', 'studytime', 'goout', 'Medu', 'Fedu']
categorical_features = ['higher', 'schoolsup', 'paid', 'guardian']
all_features = basic_features + categorical_features
# These can be left empty in the app. G1 is the earlier mark in the form
optional_features = ['subject', 'G1']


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
    number_cols = basic_features + [col for col in optional if col == 'G1']
    text_cols = categorical_features + [col for col in optional if col == 'subject']
    preprocess = ColumnTransformer([
        ('scaler', StandardScaler(), number_cols),
        ('encoder', OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False), text_cols),
    ])
    # Same settings as the app tests in the notebook
    rf_model = RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=10, max_features=0.5,
                                      class_weight='balanced', random_state=42)
    return Pipeline([('preprocess', preprocess), ('model', rf_model)])


merge_df = load_data()
merge_df['fail'] = (merge_df['G3'] < 10).astype(int)

# models.joblib has the trained models and the test students. Delete this file to train again
saved = joblib.load('models.joblib') if os.path.exists('models.joblib') else None
if saved and saved.get('features') != all_features:
    # The file is from an older version with other inputs, so train again
    saved = None
if saved:
    test_index = saved['test_index']
else:
    # Train on 80% of the students and keep 20% to test, so the models never see the test students
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_index, test_index = next(cv.split(merge_df, merge_df['fail'], find_student_id(merge_df)))
train_df = merge_df.drop(index=test_index)
test_df = merge_df.iloc[test_index].reset_index(drop=True)

# One model for every mix of optional inputs: none, subject, mark, subject + mark
if saved:
    models = saved['models']
else:
    models = {}
    for size in range(len(optional_features) + 1):
        for optional in itertools.combinations(optional_features, size):
            models[optional] = make_model(optional)
            models[optional].fit(train_df[all_features + list(optional)], train_df['fail'])
    joblib.dump({'models': models, 'test_index': test_index, 'features': all_features}, 'models.joblib', compress=3)

# Average of 25 tests: (how many of 100 flagged students failed, how many of 100 not flagged students failed)
test_results = {
    (): (49, 13),
    ('subject',): (42, 10),
    ('G1',): (59, 3),
    ('subject', 'G1'): (60, 2),
}


def get_risk(df, optional):
    return models[optional].predict_proba(df[all_features + list(optional)])[:, 1]


# Choices as (text on screen, value in the data)
yes_no = [('Yes', 'yes'), ('No', 'no')]
rating = [('1', 1), ('2', 2), ('3', 3), ('4', 4), ('5', 5)]
education = [('None', 0), ('Primary (up to class 4)', 1), ('Class 5 to 9', 2), ('Secondary (school finished)', 3), ('Higher (university)', 4)]

# Typed numbers: label, help text, smallest, biggest, whole number only
number_inputs = {
    'mark': ('Earlier mark', 'For example your mid-term mark', 0, 1000, False),
    'out_of': ('Out of', 'For example 100', 1, 1000, False),
    'pass_mark': ('Pass mark', 'For example 33 or 40', 0, 1000, False),
    'age': ('Age', '15 to 22', 15, 22, True),
    'failures': ('Classes failed before', '0 to 10, 0 if none', 0, 10, True),
    'studytime': ('Study hours per week', '0 to 80', 0, 80, False),
}
mark_names = ['mark', 'out_of', 'pass_mark']
study_numbers = ['age', 'failures', 'studytime']

# Buttons and lists: label, help text and choices
choice_inputs = {
    'higher': ('Wants higher education', None, yes_no),
    'paid': ('Extra paid classes in this subject', None, yes_no),
    'schoolsup': ('Extra support from school', None, yes_no),
    'goout': ('Going out with friends', 'Rating: 1 = never or very little, 5 = very often', rating),
    'guardian': ('Main guardian', 'If both, choose the one who does more', [('Mother', 'mother'), ('Father', 'father'), ('Other', 'other')]),
    'Medu': ("Mother's education", 'Highest level, or your best guess', education),
    'Fedu': ("Father's education", 'Highest level, or your best guess', education),
}
family_names = ['guardian', 'Medu', 'Fedu']
input_names = ['no_mark'] + mark_names + ['subject'] + study_numbers + list(choice_inputs)


def check_number(name, value):
    # Return the problem as text, or None if the number is fine
    label, _, smallest, biggest, whole = number_inputs[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return f'**{label}** must be a number.'
    if name == 'age' and not smallest <= value <= biggest:
        return f'**{label}** must be {smallest} to {biggest}. The model only learned from students of this age, so it cannot check others.'
    if not smallest <= value <= biggest:
        return f'**{label}** must be {smallest} to {biggest}.'
    if whole and value != int(value):
        return f'**{label}** must be a whole number.'


def find_problems(student):
    # Find every problem at once, so the user can fix all of them together
    numbers = [name for name in number_inputs if not student['no_mark'] or name not in mark_names]
    labels = {name: number_inputs[name][0] for name in numbers}
    labels.update({name: choice_inputs[name][0] for name in choice_inputs})

    problems = []
    empty = [labels[name] for name in input_names if name in labels and student[name] is None]
    if empty:
        problems.append(f"Not filled yet: **{', '.join(empty)}**.")
    if any(number_inputs[name][0] in empty for name in mark_names):
        problems.append("No earlier mark? Tick **I don't have a mark yet**.")
    wrong = {name: check_number(name, student[name]) for name in numbers if student[name] is not None}
    problems += [problem for problem in wrong.values() if problem]

    # Check the three mark boxes together only if each one is fine alone
    if not student['no_mark'] and all(name in wrong and not wrong[name] for name in mark_names):
        if student['mark'] > student['out_of']:
            problems.append('**Earlier mark** cannot be more than **Out of**.')
        if not 0 < student['pass_mark'] < student['out_of']:
            problems.append('**Pass mark** must be more than 0 and less than **Out of**.')
    return problems


def mark_to_20(mark, out_of, pass_mark):
    # The data uses marks from 0 to 20 with 10 as pass, so the pass mark becomes 10
    if mark < pass_mark:
        # A failing mark stays below 10, for example 32 of 100 with pass mark 33 becomes 9
        return min(9, math.floor(round(10 * mark / pass_mark, 6)))
    return math.floor(round(10 + 10 * (mark - pass_mark) / (out_of - pass_mark), 6))


def make_model_inputs(student):
    # Change the answers to the same form as the data
    row = {name: student[name] for name in choice_inputs}
    row['age'] = int(student['age'])
    row['failures'] = min(int(student['failures']), 3)
    # Less than 2, 2 to 5, 5 to 10, more than 10 hours
    hours = student['studytime']
    row['studytime'] = 1 if hours < 2 else 2 if hours <= 5 else 3 if hours <= 10 else 4
    if student['subject'] in ['math', 'por']:
        row['subject'] = student['subject']
    if not student['no_mark']:
        row['G1'] = mark_to_20(student['mark'], student['out_of'], student['pass_mark'])
    return row


def predict(real_student, *values):
    student = dict(zip(input_names, values))
    problems = find_problems(student)
    if problems:
        return '## Please fix this first\n' + '\n'.join(f'- {problem}' for problem in problems)

    # Use the model that matches the optional inputs the user filled
    row = make_model_inputs(student)
    optional = tuple(name for name in optional_features if name in row)
    score = get_risk(pd.DataFrame([row]), optional)[0]
    flagged = score >= 0.5
    flagged_failed, not_flagged_failed = test_results[optional]

    if flagged:
        result = ('## Risk of failing\nThis student may fail and may need support.\n\n'
                  f'In tests on unseen students, about **{flagged_failed} of 100** students with this result really failed.')
    else:
        result = ('## Likely to pass\nThis student has a low risk of failing.\n\n'
                  f'In tests on unseen students, about **{100 - not_flagged_failed} of 100** students with this result really passed.')
    if 'G1' not in optional:
        result += '\n\n**Without a mark, this result is a weak guess.** Add an earlier mark if you have one.'
    if row['age'] >= 20:
        result += '\n\n**Less sure for this age.** Only 14 of the 1,044 records in the data are from students aged 20 to 22.'
    result += f'\n\nRisk score: **{score:.3f}** (0.500 or more means risk of failing). This is a score, not the chance of failing.'

    mark_text = f"used as {row['G1']} of 20" if 'G1' in row else 'not used'
    subject_text = {'math': 'Maths', 'por': 'Portuguese'}.get(row.get('subject'), 'not used')
    result += f'\n\nEarlier mark: **{mark_text}**. Subject: **{subject_text}**.'

    # Show the real result only if this is a real student and the answers were not changed
    if real_student and all(real_student[name] == row[name] for name in row):
        failed = real_student['G3'] < 10
        answer = 'correct' if failed == flagged else 'wrong'
        result += (f"\n\n### What really happened\nFinal grade: **{real_student['G3']} of 20** "
                   f"({'failed' if failed else 'passed'}). The model was **{answer}**.")
    return result


# The data only has groups for study time, so a real student gets one number from inside the group
study_example = {1: 1, 2: 3, 3: 7, 4: 12}


def fill_form(row):
    # Change one student from the data to form answers
    real_student = {name: row[name] if name in categorical_features + ['subject'] else int(row[name])
                    for name in all_features + ['subject', 'G1', 'G3']}
    student = {**real_student, 'no_mark': False, 'mark': real_student['G1'], 'out_of': 20, 'pass_mark': 10}
    student['studytime'] = study_example[real_student['studytime']]
    return real_student, [student[name] for name in input_names]


def load_real_student():
    # Pick one random student from the test data
    real_student, values = fill_form(test_df.sample(1).iloc[0])
    message = (f"Real student loaded. Click **Check student**.\n\nTheir earlier mark was **{real_student['G1']} of 20**. "
               "Tick **I don't have a mark yet** to see the result without it.")
    return [real_student] + values + [message]


def show_mark(no_mark, mark, out_of, pass_mark):
    # Hide the mark boxes if there is no mark. If there is one, show how the model will read it.
    # 'hidden' keeps the boxes on the page. With visible=False the empty boxes come back as 0
    text = ''
    values = {'mark': mark, 'out_of': out_of, 'pass_mark': pass_mark}
    if not no_mark and all(value is not None and not check_number(name, value) for name, value in values.items()):
        if mark <= out_of and 0 < pass_mark < out_of:
            text = (f'The model will use this as **{mark_to_20(mark, out_of, pass_mark)} of 20** (pass is 10). '
                    'Please check the pass mark, because a wrong one can change the result.')
    return gr.Row(visible='hidden' if no_mark else True), text


# The models shown in the All test students tab (both use subject)
shown_models = {
    'No mark': ('subject',),
    'With earlier mark': ('subject', 'G1'),
}


def make_test_summary():
    text = (f"The models have never seen these **{len(test_df)} records**. {test_df['fail'].sum()} of them failed.\n\n"
            '| Model (with subject) | Failing students found | Correct risk warnings | Accuracy |\n|---|---|---|---|\n')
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
        'Classes failed before': test_df['failures'],
        'Earlier mark (of 20)': test_df['G1'],
    })
    for model_name, optional in shown_models.items():
        table[model_name] = np.where(get_risk(test_df, optional) >= 0.5, 'Risk of failing', 'Likely to pass')
    table['Final grade (of 20)'] = test_df['G3']
    table['Result'] = np.where(test_df['fail'] == 1, 'Failed', 'Passed')
    return table.sort_values('Final grade (of 20)')


def make_input(name):
    # Every box starts empty, so the result never uses an answer the user did not give
    if name in number_inputs:
        label, info, *_ = number_inputs[name]
        return gr.Number(value=None, label=label, info=info, minimum=0, min_width=180)
    label, info, choices = choice_inputs[name]
    if name in family_names:
        return gr.Dropdown(choices, value=None, label=label, info=info, filterable=False, min_width=180)
    return gr.Radio(choices, value=None, label=label, info=info, min_width=180)


# Number boxes: no minus sign (or e, +), and scrolling the page does not change the number
js = """
() => {
    document.addEventListener('beforeinput', (event) => {
        if (event.target.type === 'number' && /[-+e]/i.test(event.data || '')) event.preventDefault();
    }, true);
    document.addEventListener('wheel', () => {
        if (document.activeElement.type === 'number') document.activeElement.blur();
    }, true);
}
"""

# Keep the result on screen while filling the form on a computer.
# !important is needed, because on Hugging Face the Gradio styles load after this one
css = """
.gradio-container {overflow: clip !important;}
@media (min-width: 900px) {.side {position: sticky !important; top: 16px; align-self: flex-start;}}
"""

with gr.Blocks(title='Student Early Warning') as demo:
    gr.Markdown('# Student Early Warning\n'
                'Fill in the form to check if a student may fail at the end of the year.\n\n'
                '**This is a demo.** It learned only from students aged 15 to 22 in two schools in Portugal. '
                'For any other school, the result is only a guide and should not decide anything alone.')
    real_student = gr.State()
    form = {}
    with gr.Tab('Check one student'):
        with gr.Row():
            with gr.Column(scale=5):
                load_button = gr.Button('Load a real student (example)')
                gr.Markdown('**Add an earlier mark for a much better result.** Subject and mark are optional. The other 10 fields are needed.')
                with gr.Accordion('1. Earlier mark (optional, but helps most)', open=True):
                    with gr.Row() as mark_row:
                        for name in mark_names:
                            form[name] = make_input(name)
                    mark_note = gr.Markdown()
                    form['no_mark'] = gr.Checkbox(label="I don't have a mark yet", info='Then the result is only a weak guess. A mark in the same subject helps most.')
                with gr.Accordion('2. Student', open=True):
                    form['subject'] = gr.Radio([('Maths', 'math'), ('Portuguese', 'por'), ('Other or skip', 'other')], value='other', label='Subject (optional)',
                                               info='The model learned only from Maths and Portuguese, and Maths students failed more often (33% and 15%). '
                                                    'For any other subject choose Other, and it will not be used.')
                    # Three boxes in a row, so they line up on every screen
                    for names in [study_numbers, ['higher', 'paid', 'schoolsup'], ['goout']]:
                        with gr.Row():
                            for name in names:
                                form[name] = make_input(name)
                with gr.Accordion('3. Family', open=True):
                    with gr.Row():
                        for name in family_names:
                            form[name] = make_input(name)
            with gr.Column(scale=2, elem_classes='side'):
                check_button = gr.Button('Check student', variant='primary')
                output = gr.Markdown()
    with gr.Tab('All test students'):
        gr.Markdown(make_test_summary())
        gr.Dataframe(make_test_table(), interactive=False)
    gr.Markdown('Your answers are used only for the result and this app does not save them. '
                'Data: UCI Student Performance (Cortez and Silva, 2008), CC BY 4.0.')
    inputs = [form[name] for name in input_names]
    mark_inputs = [form[name] for name in ['no_mark'] + mark_names]
    for mark_input in mark_inputs:
        mark_input.change(show_mark, inputs=mark_inputs, outputs=[mark_row, mark_note], show_progress='hidden')
    # Gradio starts empty number boxes with 0, so make them really empty when the page opens.
    # This runs in the browser, so it does not wait for the server and never removes what the user typed
    number_boxes = [form[name] for name in number_inputs]
    demo.load(None, inputs=number_boxes, outputs=number_boxes, js='(...values) => values.map((value) => value === 0 ? null : value)')
    load_button.click(load_real_student, outputs=[real_student] + inputs + [output])
    # always_last: a click while the app is busy still counts, so the result is never from old answers
    check_button.click(predict, inputs=[real_student] + inputs, outputs=output, trigger_mode='always_last')

if __name__ == '__main__':
    # Gradio keeps old answers in the browser by default. Turn it off, because this is student data
    os.environ['GRADIO_RUN_HISTORY'] = 'False'
    demo.launch(css=css, js=js)
