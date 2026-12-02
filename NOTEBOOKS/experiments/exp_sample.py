"""
Sample experiment script.
"""
import copy as cp
import time

from helper.experiment import run_experiment
from helper.dataset import LOADING_MODE
from helper.exp_config import build_config, SELECTED_CLASSES, DATA_ROOT, TEST, TRAIN, VALIDATION
from helper.exp_records import create_experiment_record, update_experiment_record
from helper.exp_report import save_experiment_report

if __name__ == "__main__":
    exp_id = create_experiment_record()
    print(f"Created experiment with ID: {exp_id}")
    print("Experiment is running...")

    cfg = build_config(exp_id)
    cfg.name = "sample_experiment"  # TODO: set a meaningful experiment name
    cfg.prefix = exp_id

    # add data
    loading_mode = LOADING_MODE.UNIFORM_SAMPLING
    cfg.set_dataset(DATA_ROOT, TRAIN, SELECTED_CLASSES, loading_mode=loading_mode)
    cfg.set_dataset(DATA_ROOT, VALIDATION, SELECTED_CLASSES, loading_mode=loading_mode)
    cfg.set_dataset(DATA_ROOT, TEST, SELECTED_CLASSES, loading_mode=loading_mode)

    cfg.store_history = f'reports/{exp_id}_history.csv'
    cfg.model_name = f'models/{exp_id}_{int(time.time())}.keras'

    print("Datasets have been set.")

    # run experiment
    start_time = time.time()
    model, res = run_experiment(cfg, verbose=1)
    end_time = time.time()
    print(f"Experiment took {end_time - start_time:.2f} seconds.")

    update_experiment_record(exp_id, 'finished', end_time - start_time)
    save_experiment_report("reports/experiment_reports.csv", exp_id, res, round(end_time - start_time, 2))
    
    # model_name = cfg.gen_stored_model_filename()
    model.save(cfg.model_name)
    print(f"Model saved as {cfg.model_name}")

    print(f"Experiment {exp_id} results:", res)
