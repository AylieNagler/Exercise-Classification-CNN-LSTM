"""
Aylie Lapierre Nagler
Student #: 0439007
COMP-3704
Project 4 — AI Personal Trainer (prototype app)
2026-12-03
"""

from dataclasses import dataclass, field


# Class names in the order the trained model outputs them (same as demo.py)
MODEL_CLASSES = [
    'BodyWeightSquats', 'Lunges', 'PushUps', 'WallPushups',
    'PullUps', 'HandstandPushups', 'JumpingJack', 'JumpRope'
]

# Names shown on screen and spoken by the coach
DISPLAY_NAMES = {
    'BodyWeightSquats': 'Body-weight squats',
    'Lunges': 'Lunges',
    'PushUps': 'Push-ups',
    'WallPushups': 'Wall push-ups',
    'PullUps': 'Pull-ups',
    'HandstandPushups': 'Handstand push-ups',
    'JumpingJack': 'Jumping jacks',
    'JumpRope': 'Jump rope',
    'NoAction': 'No exercise',
    'NoPerson': 'No person found'
}


@dataclass
class Step:
    """
    One exercise in a workout: what to do, how many reps, rest after
    """

    exercise: str
    reps: int
    rest: int


@dataclass
class Workout:
    """
    A named circuit of steps done in order
    """

    name: str
    description: str
    steps: list = field(default_factory=list)


# Define function to get the on-screen name of a model class
def display_name(class_name):
    """
    Look up the readable name for a model class name

    Parameters:
        class_name (string model class name, or None)

    Returns:
        readable name string
    """

    # Return a dash when there is no class
    if class_name is None:
        return '–'

    # Fall back to the raw class name if it is not in the table
    return DISPLAY_NAMES.get(class_name, class_name)


# Preset circuits; jump rope is left out because pose tracking cannot count it
PRESETS = [
    Workout('Home Circuit',
            'Five exercises in a row with short rests. No equipment.',
            [Step('JumpingJack', 20, 15), Step('BodyWeightSquats', 15, 15),
             Step('PushUps', 10, 20), Step('Lunges', 12, 15),
             Step('WallPushups', 15, 0)]),
    Workout('Quick Cardio',
            'Jumping jacks and squats, twice through.',
            [Step('JumpingJack', 30, 10), Step('BodyWeightSquats', 20, 10),
             Step('JumpingJack', 30, 10), Step('BodyWeightSquats', 20, 0)]),
    Workout('Upper Body',
            'Push-up variations and pull-ups. Needs a bar and a wall.',
            [Step('PushUps', 10, 20), Step('PullUps', 5, 30),
             Step('WallPushups', 15, 20), Step('HandstandPushups', 3, 0)]),
    Workout('Demo Day',
            'Three front-facing exercises for the presentation.',
            [Step('JumpingJack', 10, 10), Step('BodyWeightSquats', 8, 10),
             Step('Lunges', 8, 0)])
]
