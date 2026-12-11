# AI Personal Trainer — prototype app

The demo app with the new screens: pick a guided workout or free play, then the trainer watches the webcam, recognises the exercise with our pose LSTM, counts reps with pose tracking, and talks you through it.

**Exercise model.** By default the app uses `MODELS/pose_lstm.h5` from `06_pose_lstm.ipynb` (9 classes, including NoAction). MediaPipe finds the body in every webcam frame (the same pass that counts reps). The app keeps the last 4 seconds and picks 16 frames evenly spread across them, the way the training clips were sampled. It turns them into the same 107 pose features as the notebook and asks the model twice a second. The model file is in the repo. If it is missing, the app stops and asks you to run the notebook.

## Run it

The demo needs its own environment. The course one (`rrc-nn-dl`, TensorFlow 2.1) can't load the model, because it was saved with Keras 3.16.

One-time setup, from the Anaconda Prompt:

```
cd "C:\RRC - FALL 2026\NEURAL NETWORKS - DEEP LEARNING\PROJECTS\PROJECT4\Exercise-Classification-CNN-LSTM\DEMO\prototype"
setup_demo_env.bat
```

It creates a Python 3.12 environment called `trainer-demo`, installs `requirements-demo.txt`, downloads the MediaPipe pose model into `models\`, and runs the tests.

Then, each time:

```
conda activate trainer-demo
python app.py            # webcam + model + rep counting
python app.py --fake     # no webcam, model or MediaPipe: fake input for testing the screens
```

- `--model path` picks the exercise model: a `.h5` from `06_pose_lstm.ipynb` (its `_settings.json` must sit next to it) or a `.keras` frame model such as `../baseline2_1795930152.keras`.
- Loading the model takes about 10 seconds, and the first prediction takes up to 20 seconds more while TensorFlow warms up. After that, a new prediction comes about every second on a laptop CPU.
- If MediaPipe is missing, the app still opens, and the top bar says "Rep counting off". Guided steps can then only move on with **Mark done** or **Skip**.

## Coach voice

The coach speaks with a **Piper** neural voice (offline, runs on the CPU). The first run downloads the voice into `models\` (about 63 MB, from Hugging Face). Every spoken line is saved in `models\voice_cache\`, and the numbers 1–30 are made at startup, so counting never lags. If Piper is missing or the download fails, the app uses the built-in Windows voice instead; the console says which one is in use.

- Pick another voice with `--voice`: `en_US-lessac-medium` (default), `en_US-amy-medium` or `en_US-hfc_female-medium`. Samples are on the [piper-voices page](https://huggingface.co/rhasspy/piper-voices).
- Change the speaking speed with `SPEED` in `coach.py` (below 1 is faster).

## Files

| File | What it does |
|---|---|
| `app.py` | Starts the app, holds the window and connects everything |
| `engine.py` | Input: webcam frames → the pose worker, plus the exercise model. `FakeEngine` replaces it with `--fake` |
| `pose_model.py` | The pose LSTM live: rebuilds the model from its settings file, keeps the recent landmarks and computes the same features as the notebook |
| `session.py` | **The tally.** Turns predictions and reps into step progress (guided) or reps and sets per exercise (free play) |
| `reps.py` | MediaPipe pose tracking in a background thread: counts reps from joint angles and passes every frame's landmarks to the pose model |
| `coach.py` | What the coach says for each event; speaks it with a Piper neural voice (built-in voice as fallback) and shows it as a caption |
| `workouts.py` | Class names and the preset workouts |
| `pages.py`, `live_page.py`, `theme.py` | Screens and styling. Change `ACCENT` in `theme.py` to try another colour |
| `tests/test_session.py` | Tests for the tally and the squat rep rule: `python -m pytest tests` |

## How the tally decides what counts

1. A prediction counts only if its confidence is at least the threshold (85% by default, set in Settings).
2. A label is trusted once 2 confident predictions in a row agree (also in Settings).
3. Every exercise's rep rule runs on every frame.
4. In guided mode, reps of the current step's exercise always count, even if the model says something else. The model is overconfident: it called a blank frame "handstand push-ups" at 100%. Reps of the exercise the model sees instead are logged as **extra**. If "Pause if I do the wrong exercise" is on, counting pauses while the model is sure it sees a different exercise.
5. In free play, a rep counts only for the trusted label. A new set starts when the exercise changes or after 8 seconds without a rep.

## Rep rules (`REP_RULES` in `reps.py`)

A rep is the measure dropping below *low*, then rising back above *high*.

| Exercise | Measure | Low | High |
|---|---|---|---|
| Squats, lunges | more bent knee angle (visible legs only) | 125° | 160° |
| Push-ups, wall push-ups | elbow angle (clearest arm) | 130° | 155° |
| Handstand push-ups | elbow angle (clearest arm) | 110° | 150° |
| Pull-ups | elbow angle (clearest arm) | 90° | 150° |
| Jumping jacks | wrist height against the torso (front view) | above the shoulders | about hip height |

Each rule only needs the joints it measures, on whichever side the camera can see, so side-on exercises count. The limits were tuned on a webcam recording on Dec 3: a low camera makes bends look shallower than they are.

Jump rope has no rule yet (there's no joint angle to measure), so it is left out of the presets.

## Known limits

- **The pose model:** 66% on the test set. Handstand push-ups, jump rope and push-ups are its strongest. **Lunges are weak live:** in training, MediaPipe often missed the person in lunge clips, and the model partly learned "missing pose = lunges". With the person tracked properly (as in the demo), lunges tend to come out as squats. Re-extracting the training poses in video mode should fix this.
- **Older TensorFlow model files:** the demo's newer Keras can't rebuild a TF 2.1 `.h5` by itself, so `pose_model.py` rebuilds the layers from `parameters` in the settings file and loads the weights. It checked out exactly: 65.77% on the test set in both environments.
- **Tom's frame model** (`baseline2`, only with `--model`) was trained on a clip-level split where every test group also appears in training, so its 98% does not apply to new people.
- **The whole body has to be in frame:** rep counting skips frames where shoulders, elbows, wrists, hips, knees or ankles aren't clearly visible.
- **Camera angle:** push-up angles read best from the side, and squats and jumping jacks from the front.
- The thresholds are first guesses. Tune them by watching the counts while someone exercises.
