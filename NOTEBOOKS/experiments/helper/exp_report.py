"""
This module provides functions to save experiment results to report file.
"""
import pandas as pd
import os

REPORT_FILE = "reports/experiment_reports.csv"
REPORT_COLUMNS = ['experiment_id', 'Val accuracy', 'Val macro F1', 'Test Accuracy',
                  'Test Loss', 'Epochs run', 'Parameters', 'Total Time']

def save_experiment_report(report_file, experiment_id, results, total_time):
    '''
    Apppend experiment results to the report file.

    Parameters:
    report_file (str): Path to the report CSV file.
    experiment_id (str): The ID of the experiment.
    results (dict): A dictionary containing experiment results.
    total_time (float): Total time taken by the experiment.
    '''
    df = pd.read_csv(report_file) if os.path.exists(report_file) else pd.DataFrame(columns=REPORT_COLUMNS)
    
    results['experiment_id'] = experiment_id
    results['Total Time'] = total_time
    new_record = pd.DataFrame([results], columns=REPORT_COLUMNS)
    df = pd.concat([df, new_record], ignore_index=True)
    df.to_csv(report_file, index=False)