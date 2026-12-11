"""
Aylie Lapierre Nagler
Student #: 0439007
COMP-3704
Project 4 — AI Personal Trainer (prototype app)
2026-12-03
"""

import os
import sys
from types import SimpleNamespace

# Let the tests import the app modules from the folder above
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from engine import crop_to_aspect
from pose_model import pose_features
from reps import RepCounter, joint_angle
from session import COUNTING, DONE, FREE, RESTING, WAITING, WRONG, Session
from workouts import Step, Workout


# Small two-step workout used by the tests
WORKOUT = Workout('Test', '', [Step('BodyWeightSquats', 3, 5), Step('Lunges', 2, 0)])


# Define function to collect the event kinds from a list of events
def kinds(events):
    """
    Pull the kind out of each event tuple

    Parameters:
        events (list of event tuples)

    Returns:
        list of kind strings
    """

    # Keep only the first item of each tuple
    return [kind for kind, _ in events]


# Define function to test that reps finish a step and start the rest
def test_reps_finish_step_and_rest():
    """
    Three squat reps complete step one and start a 5 second rest

    Parameters:
        none

    Returns:
        none
    """

    # Start a guided session
    session = Session(WORKOUT)
    session.start(0)

    # Two reps keep counting
    session.on_rep('BodyWeightSquats', 1)
    session.on_rep('BodyWeightSquats', 2)
    assert session.state == COUNTING

    # The third rep finishes the step
    events = session.on_rep('BodyWeightSquats', 3)
    assert kinds(events) == ['rep', 'step_done']
    assert session.state == RESTING

    # Reps during the rest are ignored
    assert session.on_rep('BodyWeightSquats', 4) == []

    # The rest ends after 5 seconds
    assert kinds(session.tick(8)) == ['rest_over']
    assert session.state == WAITING
    assert session.current_step.exercise == 'Lunges'


# Define function to test the stable label and wrong exercise pause
def test_wrong_exercise_pauses_when_enabled():
    """
    Two confident lunge predictions during squats pause the step

    Parameters:
        none

    Returns:
        none
    """

    # Start a session that pauses on the wrong exercise
    session = Session(WORKOUT, pause_on_wrong=True)
    session.start(0)

    # One prediction is not enough to trust
    assert session.on_prediction('Lunges', 0.9, 1) == []

    # The second one in a row sets the stable label
    assert kinds(session.on_prediction('Lunges', 0.9, 2)) == ['wrong']
    assert session.state == WRONG

    # A lunge rep is logged as extra, not toward squats
    session.on_rep('Lunges', 3)
    assert session.extras == {'Lunges': 1}
    assert session.done_counts[0] == 0

    # Squats again resume counting
    session.on_prediction('BodyWeightSquats', 0.95, 4)
    assert kinds(session.on_prediction('BodyWeightSquats', 0.95, 5)) == ['detected']
    assert session.state == COUNTING


# Define function to test counting when the model is confidently wrong
def test_expected_reps_count_when_model_is_wrong():
    """
    With pause off, squat reps still count while the model says lunges

    Parameters:
        none

    Returns:
        none
    """

    # Start a session that does not pause on the wrong exercise
    session = Session(WORKOUT)
    session.start(0)

    # The model settles on lunges
    session.on_prediction('Lunges', 1.0, 1)
    session.on_prediction('Lunges', 1.0, 2)

    # Squat reps still count toward the squat step
    session.on_rep('BodyWeightSquats', 3)
    assert session.done_counts[0] == 1

    # Lunge reps are logged as extra
    session.on_rep('Lunges', 4)
    assert session.extras == {'Lunges': 1}


# Define function to test that low confidence is ignored
def test_low_confidence_is_ignored():
    """
    Predictions under the threshold never change the label

    Parameters:
        none

    Returns:
        none
    """

    # Start a session with the default 0.85 threshold
    session = Session(WORKOUT)
    session.start(0)

    # Two weak predictions do nothing
    session.on_prediction('Lunges', 0.6, 1)
    session.on_prediction('Lunges', 0.6, 2)
    assert session.stable_label is None


# Define function to test the free play tally
def test_free_play_tally_and_sets():
    """
    Free play counts reps per exercise and starts a set after a gap

    Parameters:
        none

    Returns:
        none
    """

    # Start free play and settle on squats
    session = Session()
    session.start(0)
    assert session.state == FREE
    session.on_prediction('BodyWeightSquats', 0.9, 1)
    session.on_prediction('BodyWeightSquats', 0.9, 2)

    # Three reps in a row are one set
    for second in (3, 4, 5):
        session.on_rep('BodyWeightSquats', second)

    # A rep after a long gap starts set two
    session.on_prediction('BodyWeightSquats', 0.9, 20)
    session.on_rep('BodyWeightSquats', 20)
    assert session.tally['BodyWeightSquats'] == {'reps': 4, 'sets': 2}

    # Reps from other counters are not credited
    session.on_rep('JumpingJack', 21)
    assert 'JumpingJack' not in session.tally


# Define function to test the summary numbers
def test_summary_and_finish():
    """
    Skipping the last step ends the workout with the right summary

    Parameters:
        none

    Returns:
        none
    """

    # Finish step one with Mark done, then skip step two
    session = Session(WORKOUT)
    session.start(0)
    session.mark_done(1)
    session.tick(10)
    events = session.skip_step(11)
    assert kinds(events) == ['finished']
    assert session.state == DONE

    # One of two steps complete, 3 of 5 reps
    summary = events[0][1]['summary']
    assert summary['complete'] == 1
    assert (summary['done'], summary['planned']) == (3, 5)


# Define function to test the squat rep rule
def test_rep_counter_counts_a_squat():
    """
    A knee bending below 100 degrees and straightening again is one squat

    Parameters:
        none

    Returns:
        none
    """

    # Define function to build fake landmarks with the knee at a given x
    def pose(knee_x):
        """
        Make 33 fake landmarks for a person standing straight

        Parameters:
            knee_x (float knee position; moving it sideways bends the leg)

        Returns:
            list of 33 landmarks
        """

        # Start every point in the middle, then place the joints
        points = [SimpleNamespace(x=0.5, y=0.5, visibility=1.0) for _ in range(33)]
        points[0] = SimpleNamespace(x=0.5, y=0.1, visibility=1.0)
        for i in (11, 12):
            points[i] = SimpleNamespace(x=0.5, y=0.3, visibility=1.0)
        for i in (13, 14):
            points[i] = SimpleNamespace(x=0.5, y=0.4, visibility=1.0)
        for i in (15, 16):
            points[i] = SimpleNamespace(x=0.5, y=0.5, visibility=1.0)
        for i in (23, 24):
            points[i] = SimpleNamespace(x=0.5, y=0.6, visibility=1.0)
        for i in (25, 26):
            points[i] = SimpleNamespace(x=knee_x, y=0.75, visibility=1.0)
        for i in (27, 28):
            points[i] = SimpleNamespace(x=0.5, y=0.9, visibility=1.0)

        # Return the finished pose
        return points

    # Straight leg, deep bend, straight again
    counter = RepCounter()
    assert 'BodyWeightSquats' not in counter.update(pose(0.5))
    assert 'BodyWeightSquats' not in counter.update(pose(0.7))
    assert 'BodyWeightSquats' in counter.update(pose(0.5))

    # The angle helper gives 90 degrees for a right angle
    a = SimpleNamespace(x=0, y=1)
    b = SimpleNamespace(x=0, y=0)
    c = SimpleNamespace(x=1, y=0)
    assert round(joint_angle(a, b, c)) == 90


# Define function to test the 4:3 crop
def test_crop_to_aspect_makes_4_by_3():
    """
    A 16:9 webcam frame is cropped to 4:3 around its centre

    Parameters:
        none

    Returns:
        none
    """

    # 1280 x 720 frame with a marker column in the centre
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, 640] = 255

    # Cropped to 960 x 720, with the centre column still in the middle
    cropped = crop_to_aspect(frame)
    assert cropped.shape == (720, 960, 3)
    assert cropped[0, 480, 0] == 255

    # A tall frame loses its top and bottom instead
    assert crop_to_aspect(np.zeros((1000, 600, 3))).shape == (450, 600, 3)


# Define function to test the live pose features
def test_pose_features_shape_and_empty_frames():
    """
    Pose features have 107 values per frame and stay zero when no person was found

    Parameters:
        none

    Returns:
        none
    """

    # Two frames: one with a person, one empty
    points = np.zeros((2, 33, 4), dtype='float32')
    points[0, :, :2] = np.random.RandomState(0).uniform(0.3, 0.7, (33, 2))
    points[0, :, 3] = 1.0

    # 107 values per frame, all zero for the empty frame
    features = pose_features(points, 16 / 9)
    assert features.shape == (2, 107)
    assert not features[1].any()

    # The hips are the centre, so the mid-hip position is zero
    hips = (features[0, 46:48] + features[0, 48:50]) / 2
    assert np.allclose(hips, 0, atol=1e-5)


# Define function to test counting from a side view
def test_rep_counter_counts_side_view_push_up():
    """
    A push-up seen side-on counts even though the far arm and leg are hidden

    Parameters:
        none

    Returns:
        none
    """

    # Define function to build a side-on pose with a given near-elbow position
    def side_pose(elbow_y):
        """
        Make 33 fake landmarks: near side clear, far side hidden

        Parameters:
            elbow_y (float; dropping the elbow below the shoulder-wrist line bends it)

        Returns:
            list of 33 landmarks
        """

        # Every point starts hidden (the far side)
        points = [SimpleNamespace(x=0.5, y=0.5, visibility=0.1) for _ in range(33)]

        # Near arm (left): shoulder, elbow, wrist in a line when straight
        points[11] = SimpleNamespace(x=0.40, y=0.40, visibility=0.95)
        points[13] = SimpleNamespace(x=0.40, y=elbow_y, visibility=0.95)
        points[15] = SimpleNamespace(x=0.40, y=0.70, visibility=0.95)
        return points

    # Straight arm, bent arm (about 70 degrees), straight again: one push-up
    counter = RepCounter()
    assert 'PushUps' not in counter.update(side_pose(0.55))
    bent = side_pose(0.55)
    bent[13] = SimpleNamespace(x=0.62, y=0.55, visibility=0.95)
    assert 'PushUps' not in counter.update(bent)
    assert 'PushUps' in counter.update(side_pose(0.55))
