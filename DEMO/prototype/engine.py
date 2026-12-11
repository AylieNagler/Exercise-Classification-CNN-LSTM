"""
Aylie Lapierre Nagler
Student #: 0439007
COMP-3704
Project 4 — AI Personal Trainer (prototype app)
2026-12-03
"""

import datetime
import os
import queue
import sys
import time

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter

from reps import REP_RULES, PoseWorker
from workouts import MODEL_CLASSES, display_name


# Folder holding Tom's demo.py and predict.py (one level up)
DEMO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Define function to copy a QImage into an RGB numpy array
def image_to_rgb(image):
    """
    Convert a Qt image to an RGB numpy array (same steps as demo.py)

    Parameters:
        image (QImage)

    Returns:
        numpy array height x width x 3 of uint8
    """

    # Convert to 8-bit RGB and read the raw bytes
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    data = np.frombuffer(image.constBits(), dtype=np.uint8)

    # Drop the row padding Qt adds, then shape into pixels
    data = data.reshape(image.height(), image.bytesPerLine())
    data = data[:, :image.width() * 3]
    return data.reshape(image.height(), image.width(), 3).copy()


# Define function to crop a frame to UCF101's 4:3 shape
def crop_to_aspect(rgb, ratio=4 / 3):
    """
    Cut equal strips off the sides (or top and bottom) so the frame has the
    same width-to-height shape as the UCF101 training videos

    Parameters:
        rgb (numpy array height x width x 3)
        ratio (float width divided by height to crop to)

    Returns:
        cropped numpy array, centred on the middle of the frame
    """

    # Work out the width that matches the ratio at this height
    height, width = rgb.shape[:2]
    target_width = round(height * ratio)

    # Too wide (a 16:9 webcam): trim the left and right edges
    if width > target_width:
        left = (width - target_width) // 2
        return np.ascontiguousarray(rgb[:, left:left + target_width])

    # Too tall: trim the top and bottom edges
    target_height = round(width / ratio)
    top = (height - target_height) // 2
    return np.ascontiguousarray(rgb[top:top + target_height])


class CameraModelEngine(QObject):
    """
    Live input: webcam frames go to MediaPipe pose tracking (rep counting) and
    to an exercise model, either the pose LSTM (.h5, from
    06_pose_lstm.ipynb) or Tom's frame model (.keras); results come back
    as Qt signals
    """

    # Signals sent to the app (landmarks: 33 x 4 array for the skeleton overlay)
    frame = Signal(QImage)
    landmarks = Signal(object)
    prediction = Signal(str, float, float)
    rep = Signal(str)
    status = Signal(str)

    # Define function to set up the engine
    def __init__(self, model_path, classes=MODEL_CLASSES, parent=None):
        """
        Load the exercise model and prepare the camera and pose worker

        Parameters:
            model_path (string path to pose_lstm.h5 or a Tom .keras model)
            classes (list of class names for a .keras model, in output order)
            parent (QObject or None)

        Returns:
            none
        """

        # Set up the object
        super().__init__(parent)
        self.frame_count = 0
        self.start_time = time.monotonic()
        self.predictor = None

        # Pose worker for rep counting (and for the pose model's input)
        self.pose = PoseWorker(self)
        self.pose.rep_done.connect(self.rep)
        self.pose.status.connect(self.status)
        self.pose.pose_ready.connect(self.forward_landmarks)

        # Timer that asks for (or collects) a prediction twice a second or faster
        self.poll_timer = QTimer(self)

        # Pose LSTM: classify the landmarks the pose worker finds
        if model_path.endswith('.h5'):
            from pose_model import PoseClassifier
            self.classifier = PoseClassifier(model_path, parent=self)
            self.classifier.prediction.connect(self.prediction)
            self.pose.pose_ready.connect(self.classifier.add)
            self.poll_timer.timeout.connect(self.classifier.predict)
            self.poll_interval = 500
            self.model_name = f'pose LSTM, {len(self.classifier.classes)} classes'
            return

        # Tom's frame model: reuse his loader and predictor thread from the demo folder
        sys.path.insert(0, DEMO_DIR)
        from demo import load_model
        from predict import Frame, Predictor
        self.frame_class = Frame
        self.messages = queue.Queue()
        self.predictor = Predictor(load_model(model_path), classes=classes,
                                   subscriber=self.messages)
        self.poll_timer.timeout.connect(self.poll_predictions)
        self.poll_interval = 50
        self.model_name = f'frame model ({os.path.basename(model_path)})'

    # Define function to start the camera and threads
    def start(self):
        """
        Start the pose worker, the predictor (frame model only) and the webcam

        Parameters:
            none

        Returns:
            none
        """

        # Import camera classes here so fake mode does not need them
        from PySide6.QtMultimedia import (QCamera, QMediaCaptureSession,
                                          QMediaDevices, QVideoSink)

        # Start the background threads and the prediction timer
        if self.predictor:
            self.predictor.start()
        self.pose.start()
        self.poll_timer.start(self.poll_interval)
        self.status.emit(f'Exercise model: {self.model_name}')

        # Open the default webcam and send its frames to a video sink
        self.camera = QCamera(QMediaDevices.defaultVideoInput(), self)
        self.session = QMediaCaptureSession(self)
        self.sink = QVideoSink(self)
        self.session.setCamera(self.camera)
        self.session.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self.on_video_frame)
        self.camera.start()

    # Define function to handle one webcam frame
    def on_video_frame(self, video_frame):
        """
        Show the frame and pass it to the pose worker and the frame model

        Parameters:
            video_frame (QVideoFrame)

        Returns:
            none
        """

        # Skip empty frames
        image = video_frame.toImage()
        if image.isNull():
            return

        # Show the frame on screen
        self.frame.emit(image)
        self.frame_count += 1
        rgb = image_to_rgb(image)

        # Offer every frame to the pose worker (it skips frames while busy)
        time_ms = int((time.monotonic() - self.start_time) * 1000)
        self.pose.push_frame(rgb, time_ms)

        # Frame model only: send a 4:3 crop, like the training videos
        if self.predictor:
            stamp = datetime.datetime.now().timestamp()
            try:
                self.predictor.frame_queue.put_nowait(
                    self.frame_class(crop_to_aspect(rgb), self.frame_count, stamp))
            except queue.Full:
                pass

    # Define function to pass each frame's landmarks on for the overlay
    def forward_landmarks(self, points, time_s, aspect):
        """
        Send the pose worker's landmarks on to the app

        Parameters:
            points (array 33 x 4: x, y, z, visibility; zeros if no person)
            time_s (float frame time, unused here)
            aspect (float frame width / height, unused here)

        Returns:
            none
        """

        # Only the landmarks are needed for drawing
        self.landmarks.emit(points)

    # Define function to pass the frame model's predictions on as signals
    def poll_predictions(self):
        """
        Emit every prediction the frame model's predictor thread has queued

        Parameters:
            none

        Returns:
            none
        """

        # Empty the queue, measuring the delay since each clip ended
        while not self.messages.empty():
            message = self.messages.get_nowait()
            delay = (datetime.datetime.now().timestamp() - message.timestamp) * 1000
            self.prediction.emit(message.class_info.class_name,
                                 message.confidence, delay)

    # Define function to stop everything
    def stop(self):
        """
        Stop the camera and background threads

        Parameters:
            none

        Returns:
            none
        """

        # Stop the camera and timer
        if hasattr(self, 'camera'):
            self.camera.stop()
        self.poll_timer.stop()

        # Stop the pose worker, and the predictor thread if there is one
        self.pose.stop()
        self.pose.wait(2000)
        if self.predictor:
            try:
                self.predictor.stop()
            except queue.Full:
                pass
            self.predictor.join(timeout=2)

    # Define function to accept the exercise hint (only fake mode uses it)
    def set_hint(self, exercise):
        """
        Ignore the hint; the real engine watches the camera

        Parameters:
            exercise (string class name or None)

        Returns:
            none
        """

        # Nothing to do for live input
        return None


class FakeEngine(QObject):
    """
    Stand-in input for testing the app without a webcam, model or MediaPipe:
    it pretends to see whatever exercise the app expects and does reps
    """

    # Same signals as the real engine
    frame = Signal(QImage)
    landmarks = Signal(object)
    prediction = Signal(str, float, float)
    rep = Signal(str)
    status = Signal(str)

    # Exercises the fake cycles through in free play
    FREE_CYCLE = ['BodyWeightSquats', 'JumpingJack', 'PushUps']

    # Define function to set up the fake engine
    def __init__(self, parent=None):
        """
        Create timers for fake frames, predictions and reps

        Parameters:
            parent (QObject or None)

        Returns:
            none
        """

        # Set up the object with no exercise yet
        super().__init__(parent)
        self.hint = None
        self.ticks = 0

        # One timer for frames, one for predictions, one for reps
        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self.make_frame)
        self.predict_timer = QTimer(self)
        self.predict_timer.timeout.connect(self.make_prediction)
        self.rep_timer = QTimer(self)
        self.rep_timer.timeout.connect(self.make_rep)

    # Define function to start the fake timers
    def start(self):
        """
        Start sending fake frames, predictions and reps

        Parameters:
            none

        Returns:
            none
        """

        # Frames at about 15 fps, a prediction every 0.7 s, a rep every 1.5 s
        self.frame_timer.start(66)
        self.predict_timer.start(700)
        self.rep_timer.start(1500)
        self.status.emit('Fake mode: no camera or model')

    # Define function to stop the fake timers
    def stop(self):
        """
        Stop all fake timers

        Parameters:
            none

        Returns:
            none
        """

        # Stop each timer
        for timer in (self.frame_timer, self.predict_timer, self.rep_timer):
            timer.stop()

    # Define function to set what the fake user is doing
    def set_hint(self, exercise):
        """
        Set the exercise the fake user does next

        Parameters:
            exercise (string class name, 'free' to cycle, or None to stand still)

        Returns:
            none
        """

        # Store the hint
        self.hint = exercise

    # Define function to get the exercise being faked right now
    def current_exercise(self):
        """
        Pick the exercise to fake from the hint

        Parameters:
            none

        Returns:
            class name string, or None when standing still
        """

        # Free play cycles through a few exercises every 12 seconds
        if self.hint == 'free':
            index = (self.ticks // 120) % len(self.FREE_CYCLE)
            return self.FREE_CYCLE[index]
        return self.hint

    # Define function to draw a fake camera frame
    def make_frame(self):
        """
        Draw a grey frame naming the faked exercise and emit it

        Parameters:
            none

        Returns:
            none
        """

        # Count frames for the free play cycle
        self.ticks += 1

        # Fill a 16:9 frame with dark grey
        image = QImage(960, 540, QImage.Format.Format_RGB888)
        image.fill(QColor('#1E1E1E'))

        # Write the faked exercise in the middle
        painter = QPainter(image)
        painter.setPen(QColor('#7A7A7A'))
        painter.setFont(QFont('Segoe UI', 22))
        text = f'FAKE CAMERA\ndoing: {display_name(self.current_exercise())}'
        painter.drawText(image.rect(), Qt.AlignmentFlag.AlignCenter, text)
        painter.end()
        self.frame.emit(image)
        self.landmarks.emit(self.fake_pose())

    # Define function to make a standing stick figure with swinging arms
    def fake_pose(self):
        """
        Build fake landmarks so the skeleton overlay can be tested without a camera

        Parameters:
            none

        Returns:
            array 33 x 4 of landmarks (x, y, z, visibility)
        """

        # Arms swing up and down over about two seconds
        swing = 0.12 * np.sin(self.ticks / 5)

        # Joint positions as fractions of the frame (left side of the body first)
        joints = {0: (0.50, 0.20), 11: (0.46, 0.32), 12: (0.54, 0.32),
                  13: (0.42, 0.44 - swing), 14: (0.58, 0.44 - swing),
                  15: (0.39, 0.55 - 2 * swing), 16: (0.61, 0.55 - 2 * swing),
                  23: (0.47, 0.58), 24: (0.53, 0.58), 25: (0.46, 0.73), 26: (0.54, 0.73),
                  27: (0.46, 0.88), 28: (0.54, 0.88), 29: (0.45, 0.90), 30: (0.55, 0.90),
                  31: (0.48, 0.91), 32: (0.52, 0.91)}

        # Fill in the listed joints as clearly visible
        points = np.zeros((33, 4), dtype='float32')
        for index, (x, y) in joints.items():
            points[index] = [x, y, 0.0, 1.0]
        return points

    # Define function to send a fake prediction
    def make_prediction(self):
        """
        Emit a confident prediction of the faked exercise

        Parameters:
            none

        Returns:
            none
        """

        # Predict the faked exercise at 92% with a 140 ms delay
        exercise = self.current_exercise()
        if exercise:
            self.prediction.emit(exercise, 0.92, 140.0)

    # Define function to send a fake rep
    def make_rep(self):
        """
        Emit a rep of the faked exercise if it has a rep rule

        Parameters:
            none

        Returns:
            none
        """

        # Only exercises the pose counter knows can have reps
        exercise = self.current_exercise()
        if exercise in REP_RULES:
            self.rep.emit(exercise)
