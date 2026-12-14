import pytest
import app
from sklearn.metrics import recall_score

# A good form. Each test changes only some answers
good_form = {
    'no_mark': False, 'mark': 55, 'out_of': 100, 'pass_mark': 33, 'subject': 'math',
    'age': 17, 'failures': 0, 'studytime': 6, 'higher': 'yes', 'paid': 'no', 'schoolsup': 'no',
    'goout': 2, 'guardian': 'mother', 'Medu': 3, 'Fedu': 2,
}


def check_form(**changes):
    form = {**good_form, **changes}
    return app.predict(None, *[form[name] for name in app.input_names])


def test_good_form():
    assert 'Likely to pass' in check_form(mark=80)
    assert 'Risk of failing' in check_form(mark=10, failures=2)


def test_no_mark():
    # The empty mark boxes are fine if there is no mark
    result = check_form(no_mark=True, mark=None, out_of=None, pass_mark=None)
    assert 'weak guess' in result


@pytest.mark.parametrize('wrong', [
    {'age': 14}, {'age': 30}, {'age': 17.5}, {'failures': -1}, {'studytime': -2}, {'studytime': 200},
    {'mark': 120}, {'mark': -5}, {'pass_mark': 0}, {'pass_mark': 100}, {'age': None}, {'guardian': None},
])
def test_wrong_input(wrong):
    assert 'Please fix this first' in check_form(**wrong)


@pytest.mark.parametrize('mark, result', [(0, 0), (32, 9), (33, 10), (55, 13), (80, 17), (100, 20)])
def test_mark_to_20(mark, result):
    # Out of 100 with pass mark 33. A failing mark must stay below 10
    assert app.mark_to_20(mark, 100, 33) == result


def test_no_data_leakage():
    # No student is in both train and test, and the models never use the final grade
    student_id = app.find_student_id(app.load_data())
    assert not set(student_id[app.train_df.index]) & set(student_id[app.test_index])
    for optional in app.models:
        assert not {'G2', 'G3', 'fail', 'absences'} & set(app.all_features + list(optional))


def test_model_result():
    # If the result drops a lot, something is broken
    found = {}
    for optional in app.models:
        flagged = app.get_risk(app.test_df, optional) >= 0.5
        found[optional] = recall_score(app.test_df['fail'], flagged)
    assert found[()] > 0.4
    assert found['subject', 'G1'] > 0.85
