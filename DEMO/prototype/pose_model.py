"""
Aylie Lapierre Nagler
Student #: 0439007
COMP-3704
Project 4 — AI Personal Trainer (prototype app)
2026-12-03
"""

import json
import os
import re
import time
from collections import deque

import numpy as np
from PySide6.QtCore import QObject, Signal


# MediaPipe landmark numbers used for centring and angles (same as 06_pose_lstm)
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 23, 24, 25, 26, 27, 28

# Joint angles as (point, joint, point): elbows, shoulders, hips, knees
ANGLES = [(L_SHOULDER, L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW, R_WRIST),
          (L_ELBOW, L_SHOULDER, L_HIP), (R_ELBOW, R_SHOULDER, R_HIP),
          (L_SHOULDER, L_HIP, L_KNEE), (R_SHOULDER, R_HIP, R_KNEE),
          (L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)]

# Seconds of recent pose the model looks at, and the least it needs
WINDOW_SECONDS = 4.0
MIN_SECONDS = 1.5

# Seconds without new landmarks before the stored ones count as stale
STALE_SECONDS = 1.0

# Share of frames that must contain a person before the model is asked
MIN_PERSON_SHARE = 0.5


# Define function to measure joint angles for every frame
def joint_angles(xy):
    """
    Measure the angle at each joint in ANGLES, in degrees

    Parameters:
        xy (array frames x 33 x 2 of landmark positions)

    Returns:
        array frames x 8 of angles from 0 to 180
    """

    # Arms of each angle: joint to first point and joint to second point
    first = xy[..., [a for a, _, _ in ANGLES], :] - xy[..., [b for _, b, _ in ANGLES], :]
    second = xy[..., [c for _, _, c in ANGLES], :] - xy[..., [b for _, b, _ in ANGLES], :]

    # Angle between the two arms from their dot product
    dot = (first * second).sum(axis=-1)
    lengths = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1) + 1e-6
    return np.degrees(np.arccos(np.clip(dot / lengths, -1.0, 1.0)))


# Define function to turn raw landmarks into model features
def pose_features(points, aspect):
    """
    Centre, scale and add joint angles to raw landmarks, the same steps as
    pose_features in 06_pose_lstm.ipynb

    Parameters:
        points (array frames x 33 x 4: x, y, z, visibility)
        aspect (float width / height of the picture the landmarks came from;
                4/3 in training, the webcam's shape live)

    Returns:
        array frames x 107 of float32 features
    """

    # Positions in true proportions, and visibilities
    xy = points[..., :2].copy()
    xy[..., 0] *= aspect
    visibility = points[..., 3]

    # Frames where a person was found (visibility is all zero otherwise)
    found = visibility.sum(axis=-1) > 0

    # Measure every point from the middle of the hips, in torso lengths
    hips = xy[..., [L_HIP, R_HIP], :].mean(axis=-2, keepdims=True)
    shoulders = xy[..., [L_SHOULDER, R_SHOULDER], :].mean(axis=-2, keepdims=True)
    torso = np.maximum(np.linalg.norm(shoulders - hips, axis=-1, keepdims=True), 1e-3)
    centred = (xy - hips) / torso

    # Join positions, visibilities and angles (scaled to 0-1) for each frame
    features = np.concatenate([centred.reshape(len(points), 66),
                               visibility,
                               joint_angles(xy) / 180], axis=-1)

    # Frames with no person stay all zeros
    features[~found] = 0
    return features.astype('float32')


# Define function to rebuild the trained model and load its weights
def load_pose_model(model_path):
    """
    Rebuild the model described in its settings file and load the trained
    weights (newer Keras cannot rebuild a TF 2.1 .h5 model by itself)

    Parameters:
        model_path (string path to the .h5 file; the settings .json sits beside it)

    Returns:
        Keras model, frames per clip, list of class names
    """

    # Import here so the app opens fast in fake mode
    import keras
    from keras import layers

    # Read the settings saved by 06_pose_lstm.ipynb
    settings_path = model_path.replace('.h5', '_settings.json')
    with open(settings_path) as file:
        settings = json.load(file)
    description = settings['parameters']
    frames, classes = settings['frames'], settings['classes']

    # Model layers from the description, e.g. "LSTM(256) | dropout 0.5 after"
    model = keras.Sequential([keras.Input((frames, 107))])
    for filters, kernel in re.findall(r'Conv1D\((\d+),(\d+)\)', description):
        model.add(layers.Conv1D(int(filters), int(kernel), padding='same', activation='relu'))
    if '+ pool' in description:
        model.add(layers.MaxPooling1D(2))
    recurrent = re.findall(r'(LSTM|GRU|SimpleRNN)\((\d+)\)', description)
    for index, (name, units) in enumerate(recurrent):
        model.add(getattr(layers, name)(int(units), return_sequences=index < len(recurrent) - 1))
    model.add(layers.Dropout(float(re.search(r'dropout ([\d.]+)', description).group(1))))
    model.add(layers.Dense(len(classes), activation='softmax'))

    # Load the trained weights in layer order
    model.load_weights(model_path)
    return model, frames, classes


class PoseClassifier(QObject):
    """
    Keeps the last few seconds of pose landmarks and asks the pose LSTM
    which exercise they show
    """

    # Same signal as the other engines: class name, confidence, delay in ms
    prediction = Signal(str, float, float)

    # Define function to set up the classifier
    def __init__(self, model_path, window=WINDOW_SECONDS, parent=None):
        """
        Load the model and start with an empty landmark buffer

        Parameters:
            model_path (string path to pose_lstm.h5)
            window (float seconds of pose to classify)
            parent (QObject or None)

        Returns:
            none
        """

        # Load the model and remember its input size and classes
        super().__init__(parent)
        self.model, self.frames, self.classes = load_pose_model(model_path)
        self.window = window

        # Recent (time, landmarks, aspect) samples from the pose worker,
        # and when the last one arrived
        self.buffer = deque()
        self.last_added = time.monotonic()

        # Warm-up call so the first live prediction is not slow
        self.model(np.zeros((1, self.frames, 107), dtype='float32'), training=False)

    # Define function to store one frame's landmarks
    def add(self, points, time_s, aspect):
        """
        Add a frame's landmarks and drop ones older than the window

        Parameters:
            points (array 33 x 4, all zeros when no person was found)
            time_s (float frame time in seconds)
            aspect (float width / height of the frame)

        Returns:
            none
        """

        # Keep the sample and forget anything older than the window
        self.last_added = time.monotonic()
        self.buffer.append((time_s, points, aspect))
        while self.buffer and time_s - self.buffer[0][0] > self.window:
            self.buffer.popleft()

    # Define function to classify the current window
    def predict(self):
        """
        Pick frames evenly spread over the window, the way training clips
        were sampled, and emit the model's best guess

        Parameters:
            none

        Returns:
            none
        """

        # Stored landmarks are stale if the pose worker has gone quiet
        if time.monotonic() - self.last_added > STALE_SECONDS:
            self.buffer.clear()
            return

        # Wait until there is enough recent pose to judge
        if len(self.buffer) < 8:
            return
        times = np.array([sample[0] for sample in self.buffer])
        if times[-1] - times[0] < MIN_SECONDS:
            return

        # For each evenly spaced moment, take the nearest stored frame
        wanted = np.linspace(times[0], times[-1], self.frames)
        picks = np.abs(times[None, :] - wanted[:, None]).argmin(axis=1)
        points = np.stack([self.buffer[i][1] for i in picks])
        aspect = self.buffer[-1][2]

        # Without a person in most frames there is nothing to classify
        person_share = (points[:, :, 3].sum(axis=1) > 0).mean()
        if person_share < MIN_PERSON_SHARE:
            self.prediction.emit('NoPerson', 0.0, 0.0)
            return

        # Features, prediction and how long it took
        start = time.perf_counter()
        features = pose_features(points, aspect)[None]
        probabilities = np.asarray(self.model(features, training=False))[0]
        delay = (time.perf_counter() - start) * 1000

        # Report the most likely class
        best = int(probabilities.argmax())
        self.prediction.emit(self.classes[best], float(probabilities[best]), delay)


# Define function to find the default pose model in the repo
def default_pose_model(demo_dir):
    """
    Path of MODELS/pose_lstm.h5 in the repo, if it has been trained

    Parameters:
        demo_dir (string path of the DEMO folder)

    Returns:
        path string, or None if the model file does not exist
    """

    # MODELS sits next to DEMO in the repo
    path = os.path.join(os.path.dirname(demo_dir), 'MODELS', 'pose_lstm.h5')
    return path if os.path.exists(path) else None
