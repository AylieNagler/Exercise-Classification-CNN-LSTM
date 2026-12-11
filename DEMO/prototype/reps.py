"""
Aylie Lapierre Nagler
Student #: 0439007
COMP-3704
Project 4 — AI Personal Trainer (prototype app)
2026-12-03
"""

import math
import os
import queue
import urllib.request

import numpy as np
from PySide6.QtCore import QThread, Signal


# MediaPipe pose landmark numbers
NOSE = 0
SHOULDERS = (11, 12)
ELBOWS = (13, 14)
WRISTS = (15, 16)
HIPS = (23, 24)
KNEES = (25, 26)
ANKLES = (27, 28)

# Pose model used by newer MediaPipe versions (downloaded on first run)
POSE_MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/'
                  'pose_landmarker/pose_landmarker_lite/float16/latest/'
                  'pose_landmarker_lite.task')
POSE_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'models', 'pose_landmarker_lite.task')


# Define function to read a landmark's visibility safely
def landmark_visibility(point):
    """
    Get how sure MediaPipe is that a landmark is visible

    Parameters:
        point (landmark; some MediaPipe versions leave visibility empty)

    Returns:
        float from 0 to 1 (1 when MediaPipe gives no value)
    """

    # An empty value means the landmark was found without a score
    visibility = getattr(point, 'visibility', None)
    return 1.0 if visibility is None else float(visibility)


# Define function to get the angle at a joint
def joint_angle(a, b, c):
    """
    Measure the angle at point b between points a and c, in degrees

    Parameters:
        a (landmark with x and y)
        b (landmark with x and y, the joint)
        c (landmark with x and y)

    Returns:
        angle in degrees from 0 to 180
    """

    # Angle of each arm of the joint
    first = math.atan2(a.y - b.y, a.x - b.x)
    second = math.atan2(c.y - b.y, c.x - b.x)

    # Difference between them, folded into 0 to 180
    angle = abs(math.degrees(first - second))
    return 360 - angle if angle > 180 else angle


# Define function to check that a set of landmarks is clearly visible
def all_visible(points, indexes, min_visibility):
    """
    Check that every listed landmark is visible enough to trust

    Parameters:
        points (list of 33 pose landmarks)
        indexes (tuple of landmark numbers)
        min_visibility (float from 0 to 1)

    Returns:
        True if all of them are at least min_visibility
    """

    # Every landmark must pass
    return all(landmark_visibility(points[i]) >= min_visibility for i in indexes)


# Define function to get the knee angle from the side(s) the camera can see
def knee_angle(points, min_visibility):
    """
    Measure the more bent knee, using only legs that are clearly visible
    (side-on, the far leg is usually hidden)

    Parameters:
        points (list of 33 pose landmarks)
        min_visibility (float from 0 to 1)

    Returns:
        angle in degrees, or None if neither leg is visible
    """

    # Hip-knee-ankle angle for each visible leg
    angles = [joint_angle(points[hip], points[knee], points[ankle])
              for hip, knee, ankle in zip(HIPS, KNEES, ANKLES)
              if all_visible(points, (hip, knee, ankle), min_visibility)]

    # The more bent knee is the working one (the front leg in a lunge)
    return min(angles) if angles else None


# Define function to get the elbow angle from the arm the camera sees best
def elbow_angle(points, min_visibility):
    """
    Measure the elbow of the most visible arm

    Parameters:
        points (list of 33 pose landmarks)
        min_visibility (float from 0 to 1)

    Returns:
        angle in degrees, or None if neither arm is visible
    """

    # Arms whose shoulder, elbow and wrist are all visible, with how visible they are
    arms = []
    for shoulder, elbow, wrist in zip(SHOULDERS, ELBOWS, WRISTS):
        if all_visible(points, (shoulder, elbow, wrist), min_visibility):
            visibility = sum(landmark_visibility(points[i]) for i in (shoulder, elbow, wrist))
            arms.append((visibility, joint_angle(points[shoulder], points[elbow], points[wrist])))

    # Use the clearest arm
    return max(arms)[1] if arms else None


# Define function to measure how high the hands are
def hand_height(points, min_visibility):
    """
    Measure wrist height against the body: below 0 is above the head,
    about 1 is at the hips (needs a front view)

    Parameters:
        points (list of 33 pose landmarks)
        min_visibility (float from 0 to 1)

    Returns:
        wrist height as a fraction of torso length, or None if not visible
    """

    # Needs the nose, both wrists, shoulders and hips
    if not all_visible(points, (NOSE,) + WRISTS + SHOULDERS + HIPS, min_visibility):
        return None

    # Average wrist, shoulder and hip heights (y grows downward)
    wrist_y = sum(points[i].y for i in WRISTS) / 2
    shoulder_y = sum(points[i].y for i in SHOULDERS) / 2
    hip_y = sum(points[i].y for i in HIPS) / 2

    # Scale by torso length so distance from the camera does not matter
    torso = max(hip_y - shoulder_y, 1e-6)
    return (wrist_y - points[NOSE].y) / torso


# One rule per exercise: (measure, low, high). A rep is the measure going
# below low and then back above high.
# Limits tuned on a webcam test (Dec 3): a low camera makes bends look shallower,
# so squats bottomed out at 99-118 degrees and push-ups at 83-129 degrees on screen
REP_RULES = {
    'BodyWeightSquats': (knee_angle, 125, 160),
    'Lunges': (knee_angle, 125, 160),
    'PushUps': (elbow_angle, 130, 155),
    'WallPushups': (elbow_angle, 130, 155),
    'HandstandPushups': (elbow_angle, 110, 150),
    'PullUps': (elbow_angle, 90, 150),
    'JumpingJack': (hand_height, 0.15, 0.8)
}


class RepCounter:
    """
    Counts reps for every exercise at once from pose landmarks
    """

    # Define function to set up the counter
    def __init__(self, min_visibility=0.5):
        """
        Create one down/up tracker per exercise rule

        Parameters:
            min_visibility (float landmark visibility needed to trust a joint)

        Returns:
            none
        """

        # Store the visibility cut-off
        self.min_visibility = min_visibility

        # True once the measure has gone below low for that exercise
        self.went_low = {exercise: False for exercise in REP_RULES}

    # Define function to update all counters with one frame
    def update(self, points):
        """
        Check every exercise rule against one frame of landmarks

        Parameters:
            points (list of 33 pose landmarks)

        Returns:
            list of exercise class names that just finished a rep
        """

        # Check each rule for a full down-and-up movement
        finished = []
        for exercise, (measure, low, high) in REP_RULES.items():

            # Skip this rule if the joints it needs are hidden in this frame
            value = measure(points, self.min_visibility)
            if value is None:
                continue
            if value < low:
                self.went_low[exercise] = True
            elif value > high and self.went_low[exercise]:
                self.went_low[exercise] = False
                finished.append(exercise)
        return finished


# Define function to create a MediaPipe pose detector
def create_detector():
    """
    Create a pose detector with whichever MediaPipe API is installed

    Parameters:
        none

    Returns:
        function that takes an RGB numpy frame and a time in ms and
        returns 33 landmarks or None
    """

    # Import here so the app still opens without MediaPipe
    import mediapipe as mp

    # Older MediaPipe: the solutions API needs no model file
    if hasattr(mp, 'solutions'):
        pose = mp.solutions.pose.Pose(model_complexity=0)

        # Define function to detect with the solutions API
        def detect_old(rgb, time_ms):
            """
            Find pose landmarks in one frame

            Parameters:
                rgb (numpy array height x width x 3)
                time_ms (int frame time, unused here)

            Returns:
                list of 33 landmarks, or None
            """

            # Run the detector and return the landmarks if a body was found
            result = pose.process(rgb)
            return result.pose_landmarks.landmark if result.pose_landmarks else None
        detect_old.close = pose.close
        return detect_old

    # Newer MediaPipe: download the pose model once
    if not os.path.exists(POSE_MODEL_PATH):
        os.makedirs(os.path.dirname(POSE_MODEL_PATH), exist_ok=True)
        urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_PATH)

    # Build the landmarker in video mode
    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=POSE_MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO)
    landmarker = vision.PoseLandmarker.create_from_options(options)

    # Define function to detect with the tasks API
    def detect_new(rgb, time_ms):
        """
        Find pose landmarks in one frame

        Parameters:
            rgb (numpy array height x width x 3)
            time_ms (int frame time, must increase every call)

        Returns:
            list of 33 landmarks, or None
        """

        # Wrap the frame and run the landmarker
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(image, time_ms)
        return result.pose_landmarks[0] if result.pose_landmarks else None
    detect_new.close = landmarker.close
    return detect_new


class PoseWorker(QThread):
    """
    Background thread that runs pose tracking on the newest camera frame
    and reports finished reps
    """

    # Signals sent to the app: finished reps, every frame's landmarks
    # (33 x 4 array, frame time in seconds, frame width / height) and status
    rep_done = Signal(str)
    pose_ready = Signal(object, float, float)
    status = Signal(str)

    # Define function to set up the worker
    def __init__(self, parent=None):
        """
        Create the worker with a one-frame queue

        Parameters:
            parent (QObject or None)

        Returns:
            none
        """

        # Set up the thread and keep only the newest frame
        super().__init__(parent)
        self.frames = queue.Queue(maxsize=1)
        self.counter = RepCounter()
        self.running = True

    # Define function to hand the worker a new frame
    def push_frame(self, rgb, time_ms):
        """
        Offer a frame to the worker, dropping it if the worker is busy

        Parameters:
            rgb (numpy array height x width x 3)
            time_ms (int frame time in ms)

        Returns:
            none
        """

        # Drop the frame rather than fall behind
        try:
            self.frames.put_nowait((rgb, time_ms))
        except queue.Full:
            pass

    # Define function to stop the worker
    def stop(self):
        """
        Ask the worker loop to end

        Parameters:
            none

        Returns:
            none
        """

        # Clear the flag and wake the loop with an empty item
        self.running = False
        try:
            self.frames.put_nowait(None)
        except queue.Full:
            pass

    # Define function to run the worker loop
    def run(self):
        """
        Load the detector, then count reps on each frame until stopped

        Parameters:
            none

        Returns:
            none
        """

        # Load MediaPipe; without it the app runs with manual counting
        try:
            detect = create_detector()
            self.status.emit('Rep counting on')
        except Exception as error:
            self.status.emit(f'Rep counting off: {error}')
            return

        # Find the pose on each frame that arrives
        last_ms = -1
        while self.running:
            item = self.frames.get()
            if item is None:
                break
            rgb, time_ms = item

            # Video mode needs every timestamp to be later than the last one
            time_ms = max(time_ms, last_ms + 1)
            last_ms = time_ms

            # A bad frame is reported and skipped instead of stopping the thread
            try:
                points = detect(rgb, time_ms)
            except Exception as error:
                self.status.emit(f'Pose tracking error: {error}')
                continue

            # Pass the landmarks on for the exercise model (zeros: no person)
            array = np.zeros((33, 4), dtype='float32')
            if points is not None:
                array[:] = [[p.x, p.y, p.z, landmark_visibility(p)] for p in points]
            self.pose_ready.emit(array, time_ms / 1000, rgb.shape[1] / rgb.shape[0])

            # Count reps when a person was found
            if points is None:
                continue
            for exercise in self.counter.update(points):
                self.rep_done.emit(exercise)

        # Release MediaPipe before the thread ends
        detect.close()
