"""
Script for transforming video clips to numpy arrays for tuning hyperparameters
experiments.
"""
import os
import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Input
from helper import get_clip_label_pairs, load_sequential_frames, SELECTED_CLASSES
from helper.dataset import LOADING_MODE
from helper.exp_config import DATA_ROOT, TEST, TRAIN, VALIDATION

def _gen_out_filename(dataset_name, class_name, clip_file):
    base_name = os.path.basename(clip_file)
    name, _ = os.path.splitext(base_name)
    return (name, os.path.join(dataset_name, class_name, f"{name}.npy"))

def transform_clips(model, dataset_name, clip_paths, out_dir):
    count = 0
    clip_info = []
    features = []
    y = []
    for clip_file, label, loading_mode in clip_paths:
        class_name = SELECTED_CLASSES[label]
        clip_name, npy_path = _gen_out_filename(dataset_name, class_name, clip_file)
        clip_info.append((clip_name, npy_path, class_name, label))

        #print(f"Processing clip: {clip_file} ==> {npy_path}")
        out_file = os.path.join(out_dir, npy_path)
        #print(f"Output file: {out_file}")

        clips = load_sequential_frames(clip_file, resize=(224, 224), n_frames=16)
        clips = np.stack(clips).astype(np.float32)
        # clips' shape should be like (x, 16, 224, 224, 3)
        #print(f"Loaded clip: {clip_file} with shape {clips.shape}")

        clip_features = model.predict(clips, batch_size=1)
        features.extend(clip_features)
        y.extend([label] * len(clip_features))

        count += 1

    # Save the extracted features and labels as numpy arrays
    npz_path = os.path.join(out_dir, f"{dataset_name}.npz")
    np.savez(
        npz_path,
        features=np.array(features),
        labels=np.array(y)
    )
    print(f"Saved features and labels to {npz_path}")

    # Save the clip information as a CSV file
    df = pd.DataFrame(clip_info, columns=['clip_name', 'clip_path', 'class_name', 'label'])
    df = df.sort_values(by=['label', 'clip_name'])
    csv_path = os.path.join(out_dir, f"{dataset_name}.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved clip information to {csv_path}")


if __name__ == "__main__":
    data_root = '../../DATA'
    orig_data_dir = f'{data_root}/orig_data/ucf101/'
    output_dir = f'{data_root}/transformed'

    model_file = './models/baseline2_1795930152.keras'
    model = load_model(model_file)
    resnet_layer = model.get_layer('exp_001_TomYu585_timedistributed')
    new_model = Sequential([Input(shape=(16, 224, 224, 3)), resnet_layer])
    new_model.summary()

    dataset_names = [TRAIN, VALIDATION, TEST]

    # uniform_out_dir = f'{output_dir}/uniform'
    sequential_out_dir = f'{output_dir}/sequential'
    for name in dataset_names:
        clips_info = get_clip_label_pairs(orig_data_dir, name,
                                          LOADING_MODE.SEQUENTIAL,
                                          SELECTED_CLASSES)
        #transform_clips(clip_paths, uniform_out_dir, LOADING_MODE.UNIFORM_SAMPLING)
        transform_clips(new_model, name, clips_info, sequential_out_dir)
