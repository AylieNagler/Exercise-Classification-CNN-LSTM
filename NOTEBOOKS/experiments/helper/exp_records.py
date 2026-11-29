"""
This module maintains experiment records in `experiment_records.csv`.

It provides functions to add new experiment records and retrieve existing ones.
"""

import pandas as pd
import os
from datetime import datetime

from . import utils

EXP_RECORDS_FILE = "experiment_records.csv"
RECORD_COLUMNS = [
    'experiment_id',
    'operator',
    'purpose',
    'abstract',
    'result',
    'status',
    'created_at',
    'updated_at',
    'total_time'
]

def create_experiment_record(exp_id=None):
    """
    Add a new experiment record to the CSV file.

    Parameters:
    record (dict): A dictionary containing experiment details.
    """
    if os.path.exists(EXP_RECORDS_FILE):
        df = pd.read_csv(EXP_RECORDS_FILE)
    else:
        df = pd.DataFrame(columns=RECORD_COLUMNS)

    # Generate an experiment ID `exp_<number>_<git user>_<timestamp>`
    # Assuming you run the experiment in the project directory
    git_info = utils.get_git_info()
    if exp_id is None:
        exp_number = len(df) + 1
        timestamp = int(datetime.now().timestamp())
        exp_id = f"exp_{exp_number:03d}_{git_info['user_name']}_{timestamp}"
    record = {
        'experiment_id': exp_id,
        'operator': git_info['user_name'],
        'purpose': '.',
        'abstract': '.',
        'result': '.',
        'status': 'running',
        'created_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'updated_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'total_time': 0.0
    }
    df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)

    df.to_csv(EXP_RECORDS_FILE, index=False)

    return exp_id

def update_experiment_record(exp_id, status=None, total_time=None):
    """
    Update an existing experiment record.

    Parameters:
    exp_id (str): The experiment ID to update.
    status (str, optional): The new status of the experiment.
    total_time (float, optional): The total time taken by the experiment.
    """
    if os.path.exists(EXP_RECORDS_FILE):
        df = pd.read_csv(EXP_RECORDS_FILE)
    else:
        return

    idx = df.index[df['experiment_id'] == exp_id].tolist()
    if not idx:
        return
    idx = idx[0]

    if status is not None:
        df.at[idx, 'status'] = status
    if total_time is not None:
        df.at[idx, 'total_time'] = total_time

    df.at[idx, 'updated_at'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df.to_csv(EXP_RECORDS_FILE, index=False)

def _initialize_records_file():
    """
    Initialize the experiment records CSV file with the required columns if it doesn't exist.
    """
    if not os.path.exists(EXP_RECORDS_FILE):
        df = pd.DataFrame(columns=RECORD_COLUMNS)
        df.to_csv(EXP_RECORDS_FILE, index=False)

_initialize_records_file()

