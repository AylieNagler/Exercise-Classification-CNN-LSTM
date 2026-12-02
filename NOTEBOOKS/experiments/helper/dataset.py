import pandas as pd
import cv2
import numpy as np
import os
import tensorflow as tf
from itertools import repeat

from enum import unique, Enum, auto

@unique
class LOADING_MODE(Enum):
    # Read consecutive frames sequentially from the video clip file
    SEQUENTIAL = auto()
    # Sample frames uniformly across the video clip
    UNIFORM_SAMPLING = auto()
    # Sample frames at a fixed stride across the video clip
    FIXED_STRIDE = auto()

INTERVAL_STEP = 4

def _load_sequential_frames(clip_file, resize=None, n_frames=16):
    '''
    Load consecutive frames sequentially from a video clip file.

    Parameters:
    - clip_file: Path to the video clip file.
    - resize: Tuple (width, height) to resize frames, or None to keep original size.
    - n_frames: Number of frames per clip.
    '''
    # create video capture entity
    cap = cv2.VideoCapture(clip_file)
    
    clips = []
    frames = []
    while True:
        if len(frames) == n_frames:
            clips.append(frames)
            frames = []

        # read the next frame from the video
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if resize:
            frame = cv2.resize(frame, resize)

        frames.append(frame)

    cap.release()
    
    return clips

def _load_uniform_sampling_frames(clip_file, resize=None, n_frames=16):
    '''
    Load frames uniformly sampled across a video clip file.

    Parameters:
    - clip_file: Path to the video clip file.
    - resize: Tuple (width, height) to resize frames, or None to keep original size.
    - n_frames: Number of frames per clip.
    '''
    cap = cv2.VideoCapture(clip_file)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        cap.release()
        return []

    indices = np.linspace(0, total_frames - 1, n_frames, dtype=int)
    clips = []
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if resize:
            frame = cv2.resize(frame, resize)
        frames.append(frame)
    cap.release()

    if len(frames) == n_frames:
        clips.append(frames)

    return clips

def _load_fixed_interval_frames(clip_file, resize=None, n_frames=16, step=4):
    '''
    Load frames from a video clip file at fixed intervals.

    Parameters:
    - clip_file: Path to the video clip file.
    - resize: Tuple (width, height) to resize frames, or None to keep original size.
    - n_frames: Number of frames per clip.
    - step: Interval between frames.
    '''
    cap = cv2.VideoCapture(clip_file)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        cap.release()
        return []

    clips = []
    frames = []
    for idx in range(0, total_frames, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if resize:
            frame = cv2.resize(frame, resize)
        frames.append(frame)

        if len(frames) == n_frames:
            clips.append(frames)
            frames = []

    cap.release()
    return clips

def _load_clips(clip_file, resize=None, loading_mode=LOADING_MODE.SEQUENTIAL, n_frames=16):
    # ensure the clip file name is a standard string
    if isinstance(clip_file, bytes):
        clip_file = clip_file.decode('utf-8')

    match loading_mode:
        case LOADING_MODE.SEQUENTIAL:
            return _load_sequential_frames(clip_file, resize=resize, n_frames=n_frames)
        case LOADING_MODE.UNIFORM_SAMPLING:
            return _load_uniform_sampling_frames(clip_file, resize=resize, n_frames=n_frames)
        case LOADING_MODE.FIXED_INTERVAL:
            return _load_fixed_interval_frames(clip_file, resize=resize, n_frames=n_frames, step=INTERVAL_STEP)
        case _:
            raise NotImplementedError(f"Loading mode {loading_mode} not implemented.")

def _load_clip_info(data_root, dataset_type, scope=None):
    info_file = data_root + dataset_type + '.csv'
    df = pd.read_csv(info_file)
    if scope:
        df = df[df['label'].isin(scope)]

    return df

def _get_clip_label_pairs(data_root, dataset_type, loading_mode, sample_classes):
    df = _load_clip_info(data_root, dataset_type, scope=sample_classes)
    df['clip_path'] = data_root + df['clip_path'].astype(str)

    class_map = {label: np.int32(idx) for idx, label in enumerate(sample_classes)}
    clip_files = df['clip_path'].tolist()
    labels = df['label'].map(class_map).tolist()
    return list(zip(clip_files, labels, repeat(loading_mode)))

def _clip_generator(clip_label_pairs):
    for clip_file, label, loading_mode in clip_label_pairs:
        # print(f"Processing clip: {clip_file}", flush=True)
        if not os.path.exists(clip_file):
            # print(f"Clip not found: {clip_file}", flush=True)
            continue

        clips = _load_clips(clip_file,
                            resize=(224, 224),
                            loading_mode=loading_mode,
                            n_frames=16)
        #print(f"Loaded clip: {clip_file} with shape {np.array(clips).shape}", flush=True)
        for clip in clips:
            yield np.stack(clip).astype(np.float32), label

def create_tf_dataset(data_root, dataset_type, loading_mode, sample_classes, batch_size=8):
    clip_label_pairs = _get_clip_label_pairs(data_root, dataset_type, loading_mode, sample_classes)

    dataset = tf.data.Dataset.from_generator(
        lambda: _clip_generator(clip_label_pairs),
        output_signature=(
            tf.TensorSpec(shape=(16, 224, 224, 3), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.int32)
        )
    )

    dataset = dataset.map(
        lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(batch_size)

    return dataset.prefetch(tf.data.AUTOTUNE)