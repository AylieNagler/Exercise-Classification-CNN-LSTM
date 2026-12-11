"""
Aylie Lapierre Nagler
Student #: 0439007
COMP-3704
Project 4 — AI Personal Trainer (prototype app)
2026-12-03

Run from the DEMO/prototype folder:
    python app.py            live webcam, model and pose tracking
    python app.py --fake     no webcam or model, for testing the screens
"""

import argparse
import os
import sys
import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QApplication, QMainWindow, QStackedWidget,
                               QVBoxLayout, QWidget)

from coach import DEFAULT_VOICE, Coach
from engine import DEMO_DIR, CameraModelEngine, FakeEngine
from pose_model import default_pose_model
from live_page import LivePage
from pages import HistoryPage, Header, HomePage, PreviewPage, SettingsPage
from session import DONE, RESTING, Session
from session_log import SessionLogger
from theme import apply_theme
from workouts import PRESETS


# Model the demo uses by default: the pose LSTM from 06_pose_lstm.ipynb
# (MODELS/pose_lstm.h5 in the repo); None if that file is missing
DEFAULT_MODEL = default_pose_model(DEMO_DIR)


class SessionClock:
    """
    Stopwatch for the session that stands still while paused
    """

    # Define function to set up the clock
    def __init__(self):
        """
        Create a stopped clock at zero

        Parameters:
            none

        Returns:
            none
        """

        # Start time, time spent paused, and when the pause began
        self.started = time.monotonic()
        self.paused_total = 0.0
        self.paused_at = None

    # Define function to read the clock
    def now(self):
        """
        Get seconds since start, not counting pauses

        Parameters:
            none

        Returns:
            float seconds
        """

        # While paused, the clock stays at the moment of the pause
        current = self.paused_at or time.monotonic()
        return current - self.started - self.paused_total

    # Define function to pause or resume the clock
    def set_paused(self, paused):
        """
        Stop or restart the clock

        Parameters:
            paused (bool)

        Returns:
            none
        """

        # Remember when the pause began, or add its length on resume
        if paused and self.paused_at is None:
            self.paused_at = time.monotonic()
        elif not paused and self.paused_at is not None:
            self.paused_total += time.monotonic() - self.paused_at
            self.paused_at = None


class MainWindow(QMainWindow):
    """
    The app window: light pages for choosing and reviewing, the dark live
    page for working out, and the wiring between input, session and coach
    """

    # Define function to build the window
    def __init__(self, engine, voice=DEFAULT_VOICE):
        """
        Create all pages and connect the engine and coach to them

        Parameters:
            engine (CameraModelEngine or FakeEngine)
            voice (string Piper voice name for the coach)

        Returns:
            none
        """

        # Set up the window
        super().__init__()
        self.setWindowTitle('AI Personal Trainer')
        self.resize(1280, 800)
        self.engine = engine
        self.session = None
        self.session_name = ''
        self.clock = SessionClock()
        self.paused = False

        # Light shell: header above a stack of light pages
        self.header = Header()
        self.settings = SettingsPage()
        self.home = HomePage()
        self.preview = PreviewPage(self.settings)
        self.history = HistoryPage()
        self.light_pages = QStackedWidget()
        for page in (self.home, self.preview, self.history, self.settings):
            self.light_pages.addWidget(page)
        shell = QWidget()
        shell_layout = QVBoxLayout(shell)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)
        shell_layout.addWidget(self.header)
        shell_layout.addWidget(self.light_pages, 1)

        # Top level: light shell or the live page
        self.live = LivePage()
        self.screens = QStackedWidget()
        self.screens.addWidget(shell)
        self.screens.addWidget(self.live)
        self.setCentralWidget(self.screens)

        # Coach voice and captions
        self.coach = Coach(voice, self)
        self.coach.said.connect(self.live.caption.setText)

        # Log of every prediction, rep and coach line in a session
        self.logger = SessionLogger()
        self.coach.said.connect(lambda line: self.log_event('coach', note=line))

        # Connect pages, engine and controls
        self.connect_pages()
        self.connect_engine()

        # Timer that drives rests, idle nudges and the clock
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.on_tick)
        self.timer.start(250)
        self.open_tab('Train')

    # Define function to connect page signals
    def connect_pages(self):
        """
        Wire up navigation and session controls

        Parameters:
            none

        Returns:
            none
        """

        # Navigation
        self.header.tab_clicked.connect(self.open_tab)
        self.home.workout_chosen.connect(self.show_preview)
        self.home.free_play.connect(lambda: self.start_session(None))
        self.preview.back.connect(lambda: self.open_tab('Train'))
        self.preview.start.connect(self.start_session)
        self.history.detail.again.connect(self.repeat_session)

        # Live session controls
        self.live.pause_toggled.connect(self.set_paused)
        self.live.mute_toggled.connect(lambda muted: setattr(self.coach, 'muted', muted))
        self.live.end.connect(self.end_session)
        self.live.skip.connect(lambda: self.apply(self.session.skip_step(self.clock.now())))
        self.live.mark_done.connect(lambda: self.apply(self.session.mark_done(self.clock.now())))

    # Define function to connect engine signals
    def connect_engine(self):
        """
        Route camera frames, predictions and reps to the live page and session

        Parameters:
            none

        Returns:
            none
        """

        # Frames and status text
        self.engine.frame.connect(self.on_frame)
        self.engine.landmarks.connect(self.live.set_pose)
        self.engine.status.connect(self.header.status.setText)

        # Predictions and reps
        self.engine.prediction.connect(self.on_prediction)
        self.engine.rep.connect(self.on_rep)

    # Define function to switch light tabs
    def open_tab(self, name):
        """
        Show the Train, History or Settings tab

        Parameters:
            name (string tab name)

        Returns:
            none
        """

        # Pick the page for the tab and show the light shell
        page = {'Train': self.home, 'History': self.history,
                'Settings': self.settings}[name]
        if name == 'History':
            self.history.show_list()
        self.light_pages.setCurrentWidget(page)
        self.header.select(name)
        self.screens.setCurrentIndex(0)

    # Define function to open the preview of a workout
    def show_preview(self, workout):
        """
        Show a workout before starting it

        Parameters:
            workout (Workout)

        Returns:
            none
        """

        # Fill and show the preview page
        self.preview.set_workout(workout)
        self.light_pages.setCurrentWidget(self.preview)

    # Define function to start a session
    def start_session(self, workout):
        """
        Create a session with the current settings and open the live page

        Parameters:
            workout (Workout, or None for free play)

        Returns:
            none
        """

        # New session and a fresh clock
        self.session = Session(workout,
                               threshold=self.settings.threshold.value() / 100,
                               stable_count=self.settings.stable.value(),
                               pause_on_wrong=self.settings.pause.isChecked())
        self.session_name = workout.name if workout else 'Free play'
        self.clock = SessionClock()
        self.paused = False

        # Start a new log file for this session
        path = self.logger.start(self.session_name)
        print(f'Logging this session to {path}')
        self.log_event('session', note=f'start, threshold {self.session.threshold}, '
                                       f'{self.session.stable_count} in a row')

        # Set up the coach and the live page
        self.coach.muted = not self.settings.voice.isChecked()
        self.live.mute_button.setChecked(self.coach.muted)
        self.live.setup(self.session, self.session_name)
        self.screens.setCurrentWidget(self.live)
        self.apply(self.session.start(self.clock.now()))

    # Define function to start a workout from History again
    def repeat_session(self, name):
        """
        Start the same workout (or free play) again

        Parameters:
            name (string workout name, or 'Free play')

        Returns:
            none
        """

        # Find the preset with that name; anything else is free play
        workout = next((preset for preset in PRESETS if preset.name == name), None)
        self.start_session(workout)

    # Define function to end the session early
    def end_session(self):
        """
        Finish the session when End is pressed

        Parameters:
            none

        Returns:
            none
        """

        # Finish and show the summary
        if self.session:
            self.apply(self.session.finish(self.clock.now()))

    # Define function to pause or resume
    def set_paused(self, paused):
        """
        Stop or restart the clock and the counting

        Parameters:
            paused (bool)

        Returns:
            none
        """

        # Pause the clock and ignore input while paused
        self.paused = paused
        self.clock.set_paused(paused)

    # Define function to show a camera frame
    def on_frame(self, image):
        """
        Pass a camera frame to the live page while it is open

        Parameters:
            image (QImage)

        Returns:
            none
        """

        # Only draw frames when the live page is showing
        if self.screens.currentWidget() is self.live:
            self.live.show_frame(image)

    # Define function to take in a prediction
    def on_prediction(self, label, confidence, delay):
        """
        Show a prediction and pass it to the session

        Parameters:
            label (string class name)
            confidence (float)
            delay (float milliseconds)

        Returns:
            none
        """

        # Always show it; only count and log it during an unpaused session
        self.live.show_prediction(label, confidence, delay)
        if self.session and not self.paused and self.session.state != DONE:
            events = self.session.on_prediction(label, confidence, self.clock.now())
            self.log_event('prediction', label=label, confidence=confidence, delay=delay)
            self.apply(events)

    # Define function to take in a rep
    def on_rep(self, exercise):
        """
        Pass a counted rep to the session

        Parameters:
            exercise (string class name)

        Returns:
            none
        """

        # Only count and log reps during an unpaused session
        if self.session and not self.paused and self.session.state != DONE:
            events = self.session.on_rep(exercise, self.clock.now())
            kinds = [kind for kind, _ in events]
            counted = 'yes' if 'rep' in kinds else 'extra' if 'extra' in kinds else 'no'
            self.log_event('rep', label=exercise, counted=counted)
            self.apply(events)

    # Define function to run the regular update
    def on_tick(self):
        """
        Advance session timers and redraw the live page

        Parameters:
            none

        Returns:
            none
        """

        # Only while a live session is on screen
        if self.session is None or self.screens.currentWidget() is not self.live:
            return

        # Advance timers unless paused, then redraw
        now = self.clock.now()
        if not self.paused:
            self.apply(self.session.tick(now))
        if self.screens.currentWidget() is self.live:
            self.live.refresh(self.session, now, now)

    # Define function to act on session events
    def apply(self, events):
        """
        Let the coach speak, update the fake input, and show the summary at the end

        Parameters:
            events (list of event tuples from Session)

        Returns:
            none
        """

        # Coach speaks each event
        self.coach.handle(events)

        # Tell the input what the user should be doing now (used by fake mode)
        if self.session.guided:
            step = self.session.current_step
            resting = self.session.state == RESTING
            self.engine.set_hint(None if resting or step is None else step.exercise)
        else:
            self.engine.set_hint('free')

        # Show the summary when the session finishes, and close its log
        for kind, data in events:
            if kind == 'finished':
                self.log_event('session', note='end')
                self.logger.save_summary(self.session_name, data['summary'])
                self.logger.close()
                self.open_tab('History')
                self.history.show_session(self.logger.path)

    # Define function to write one row to the session log
    def log_event(self, event, **details):
        """
        Log an event with the current session state, if a session is running

        Parameters:
            event (string 'prediction', 'rep', 'coach' or 'session')
            details (keyword values for SessionLogger.log: label, confidence, delay, counted, note)

        Returns:
            none
        """

        # Only while a session exists
        if self.session is not None:
            self.logger.log(self.session, self.clock.now(), event, **details)

    # Define function to clean up on close
    def closeEvent(self, event):
        """
        Stop the engine threads before the window closes

        Parameters:
            event (QCloseEvent)

        Returns:
            none
        """

        # Stop input and the coach's voice thread, close the log, then close
        self.engine.stop()
        self.coach.stop()
        self.logger.close()
        event.accept()


# Define function to start the app
def main():
    """
    Read the options, create the input engine and show the window

    Parameters:
        none

    Returns:
        app exit code
    """

    # Command line options
    parser = argparse.ArgumentParser(description='AI Personal Trainer prototype')
    parser.add_argument('--fake', action='store_true', help='run without camera or model')
    parser.add_argument('--voice', default=DEFAULT_VOICE,
                        help='Piper voice, e.g. en_US-lessac-medium, en_US-amy-medium, en_US-hfc_female-medium')
    parser.add_argument('--model', default=DEFAULT_MODEL,
                        help='pose_lstm.h5 (pose model) or a .keras frame model')
    args = parser.parse_args()

    # The real demo needs a trained model
    if not args.fake and not args.model:
        parser.error('MODELS/pose_lstm.h5 was not found. Run NOTEBOOKS/06_pose_lstm.ipynb '
                     'to train it, or pass --model.')

    # Create the app and apply the style
    app = QApplication(sys.argv)
    apply_theme(app)

    # Fake input for testing, or the real camera and model
    if args.fake:
        engine = FakeEngine()
    else:
        print(f'Loading {args.model}, this takes a moment...')
        engine = CameraModelEngine(args.model)

    # Show the window and start the input
    window = MainWindow(engine, args.voice)
    window.show()
    engine.start()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
