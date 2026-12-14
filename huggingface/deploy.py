# Upload the app and the trained models to Hugging Face. GitHub Actions runs this after the tests pass
import os
import shutil
import sys
import time
from huggingface_hub import HfApi

space = 'SiamFS/student-early-warning'

# Free Hugging Face Spaces run on ZeroGPU, which needs one GPU function to start.
# The models run on CPU, so this function is never called
gpu_code = '''import spaces


@spaces.GPU(duration=1)
def gpu_not_used():
    pass


'''


def make_folder():
    # Put everything the live app needs in one folder
    shutil.rmtree('space', ignore_errors=True)
    os.makedirs('space/data')
    for file in ['huggingface/README.md', 'huggingface/requirements.txt', 'models.joblib']:
        shutil.copy(file, 'space')
    for file in ['data/student-mat.csv', 'data/student-por.csv']:
        shutil.copy(file, 'space/data')
    with open('app.py', encoding='utf8') as file:
        app_code = file.read()
    with open('space/app.py', 'w', encoding='utf8', newline='\n') as file:
        file.write(gpu_code + app_code)


def wait_until_running(api, version):
    # Wait up to 10 minutes for the new version to start
    for _ in range(60):
        runtime = api.get_space_runtime(space)
        print(runtime.stage)
        if 'ERROR' in runtime.stage:
            sys.exit('The live app did not start')
        if runtime.stage == 'RUNNING' and runtime.raw.get('sha') == version:
            return
        time.sleep(10)
    sys.exit('The live app took too long to start')


if __name__ == '__main__':
    token = os.environ.get('HF_TOKEN')
    if not token:
        print('::warning::HF_TOKEN is not set, so the live app was not updated')
        sys.exit()
    make_folder()
    api = HfApi(token=token)
    api.upload_folder(folder_path='space', repo_id=space, repo_type='space', commit_message='Update from GitHub')
    wait_until_running(api, api.space_info(space).sha)
    print('The live app is updated')
