"""
Aylie Lapierre Nagler
Student #: 0439007
COMP-3704
Project 4 — AI Personal Trainer (prototype app)
2026-12-03
"""

import math
import time

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap, QTextCursor
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit,
                               QProgressBar, QPushButton, QSizePolicy, QStackedWidget,
                               QVBoxLayout, QWidget)

from pages import clear_layout, make_label, make_rule
from session import COUNTING, RESTING, WAITING, WRONG
from session_log import LOG_HEADING, format_run
from theme import ACCENT_ON_DARK, DARK_LINE, DARK_MUTED, DARK_TEXT, WARNING, display_font
from workouts import MODEL_CLASSES, display_name


# Lines of the skeleton overlay (MediaPipe landmark numbers): arms, torso, legs, feet
SKELETON = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12), (11, 23), (12, 24), (23, 24),
            (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (27, 31),
            (28, 30), (30, 32), (28, 32)]

# Seconds before an old skeleton stops being drawn
SKELETON_TIMEOUT = 0.5

# Most lines kept in the on-screen prediction log
LOG_LINES = 300

# What counts as a rep, shown while counting
REP_HINTS = {
    'BodyWeightSquats': 'A rep counts when your knees bend past 125° and you stand back up.',
    'Lunges': 'A rep counts when your front knee bends past 125° and straightens again.',
    'PushUps': 'A rep counts when your elbows bend past 130° and you push back up.',
    'WallPushups': 'A rep counts when your elbows bend past 130° and straighten again.',
    'HandstandPushups': 'A rep counts when your elbows bend past 110° and straighten again.',
    'PullUps': 'A rep counts when your elbows bend past 90° and you lower back down.',
    'JumpingJack': 'A rep counts when your hands go above your shoulders and back down.'
}


class LivePage(QWidget):
    """
    Dark focus screen for a live session: camera, model output, coach
    caption, and either step progress (guided) or a tally (free play)
    """

    # Signals for the session controls
    pause_toggled = Signal(bool)
    mute_toggled = Signal(bool)
    end = Signal()
    skip = Signal()
    mark_done = Signal()

    # Define function to build the live page
    def __init__(self):
        """
        Create the header, camera area and right-hand rail

        Parameters:
            none

        Returns:
            none
        """

        # Set up the page
        super().__init__()
        self.setObjectName('darkPage')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        page = QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)

        # On-screen prediction logs, one per rail, and the run of the same
        # label being written on the last line
        self.logs = []
        self.log_run = None

        # Header and body
        page.addWidget(self.build_header())
        page.addWidget(make_rule('ruleNight'))
        body = QHBoxLayout()
        body.setSpacing(0)
        body.addWidget(self.build_video(), 1)
        self.rail = QStackedWidget()
        self.rail.setObjectName('rail')
        self.rail.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.rail.setFixedWidth(400)
        self.rail.addWidget(self.build_guided_panel())
        self.rail.addWidget(self.build_free_panel())
        body.addWidget(self.rail)
        page.addLayout(body, 1)

    # Define function to build the header bar
    def build_header(self):
        """
        Create the title, progress segments, clock and control buttons

        Parameters:
            none

        Returns:
            QWidget
        """

        # Header with a top row and a row of step segments
        header = QWidget()
        column = QVBoxLayout(header)
        column.setContentsMargins(24, 12, 24, 12)
        top = QHBoxLayout()
        top.setSpacing(12)
        column.addLayout(top)

        # Title, step text and clock
        self.title = make_label('', font=display_font(19))
        self.step_text = make_label('', 'mutedDark')
        self.clock = make_label('00:00', font=display_font(20))
        top.addWidget(self.title)
        top.addWidget(self.step_text)
        top.addStretch()
        top.addWidget(self.clock)

        # Pause, mute and end buttons
        self.pause_button = QPushButton('Pause')
        self.pause_button.setCheckable(True)
        self.pause_button.toggled.connect(self.on_pause)
        self.mute_button = QPushButton('Mute coach')
        self.mute_button.setCheckable(True)
        self.mute_button.toggled.connect(self.mute_toggled)
        self.skeleton_button = QPushButton('Skeleton')
        self.skeleton_button.setCheckable(True)
        self.skeleton_button.setChecked(True)
        end_button = QPushButton('End')
        end_button.clicked.connect(self.end)
        for button in (self.pause_button, self.mute_button, self.skeleton_button, end_button):
            top.addWidget(button)

        # Latest landmarks for the skeleton overlay, and when they arrived
        self.pose_points = None
        self.pose_time = 0.0

        # Row of step segments, filled in by setup()
        self.segments = QGridLayout()
        self.segments.setHorizontalSpacing(4)
        self.segments.setVerticalSpacing(4)
        column.addLayout(self.segments)
        return header

    # Define function to build the camera area
    def build_video(self):
        """
        Create the camera picture with the model bar above and coach bar below

        Parameters:
            none

        Returns:
            QWidget
        """

        # Black area holding three rows
        video = QWidget()
        video.setObjectName('video')
        video.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        column = QVBoxLayout(video)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)

        # What the model sees, top left
        self.model_text = make_label('MODEL SEES  –', 'mutedDark')
        self.model_text.setContentsMargins(14, 10, 14, 10)
        column.addWidget(self.model_text)

        # The camera picture, allowed to shrink with the window
        self.picture = QLabel()
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.picture.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        column.addWidget(self.picture, 1)

        # Coach caption bar at the bottom
        bar = QWidget()
        bar.setObjectName('darkBar')
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        row = QHBoxLayout(bar)
        row.setContentsMargins(20, 14, 20, 14)
        row.addWidget(make_label('COACH', 'mutedDark'))
        self.caption = make_label('', wrap=True)
        self.caption.setStyleSheet('font-size: 18px;')
        row.addWidget(self.caption, 1)
        column.addWidget(bar)
        return video

    # Define function to build the guided rail
    def build_guided_panel(self):
        """
        Create the status, exercise, big count, hint and next list

        Parameters:
            none

        Returns:
            QWidget
        """

        # Panel with padding
        panel = QWidget()
        column = QVBoxLayout(panel)
        column.setContentsMargins(28, 28, 28, 24)
        column.setSpacing(8)

        # Status line and exercise name
        self.status = make_label('', font=display_font(12))
        self.exercise = make_label('', font=display_font(30), wrap=True)
        column.addWidget(self.status)
        column.addWidget(self.exercise)

        # Big count and its target
        count_row = QHBoxLayout()
        self.count = make_label('0', font=display_font(96))
        self.target = make_label('', 'mutedDark')
        self.target.setStyleSheet('font-size: 20px;')
        count_row.addWidget(self.count)
        count_row.addWidget(self.target, 1, Qt.AlignmentFlag.AlignBottom)
        column.addLayout(count_row)

        # Progress bar and hint
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        column.addWidget(self.progress)
        self.hint = make_label('', 'mutedDark', wrap=True)
        column.addWidget(self.hint)

        # Live prediction log fills the free space
        column.addSpacing(12)
        self.add_prediction_log(column)

        # Up next list
        column.addWidget(make_rule('ruleNight'))
        column.addWidget(make_label('NEXT', 'mutedDark'))
        self.next_list = QVBoxLayout()
        column.addLayout(self.next_list)

        # Skip and mark done buttons
        buttons = QHBoxLayout()
        skip_button = QPushButton('Skip')
        skip_button.clicked.connect(self.skip)
        done_button = QPushButton('Mark done')
        done_button.clicked.connect(self.mark_done)
        buttons.addWidget(skip_button)
        buttons.addWidget(done_button)
        column.addSpacing(8)
        column.addLayout(buttons)
        return panel

    # Define function to build the free play rail
    def build_free_panel(self):
        """
        Create the tally table and the active and resting times

        Parameters:
            none

        Returns:
            QWidget
        """

        # Panel with padding
        panel = QWidget()
        column = QVBoxLayout(panel)
        column.setContentsMargins(28, 24, 28, 24)

        # Tally table, filled in by refresh()
        self.tally = QGridLayout()
        self.tally.setHorizontalSpacing(12)
        self.tally.setVerticalSpacing(10)
        column.addLayout(self.tally)
        column.addSpacing(18)

        # Active and resting times
        times = QGridLayout()
        times.addWidget(make_label('ACTIVE', 'mutedDark'), 0, 0)
        times.addWidget(make_label('RESTING', 'mutedDark'), 0, 1)
        self.active = make_label('0:00', font=display_font(30))
        self.resting = make_label('0:00', 'mutedDark', display_font(30))
        times.addWidget(self.active, 1, 0)
        times.addWidget(self.resting, 1, 1)
        column.addLayout(times)

        # Live prediction log fills the free space
        column.addSpacing(18)
        self.add_prediction_log(column)
        return panel

    # Define function to add a live prediction log to a rail
    def add_prediction_log(self, column):
        """
        Add a heading and a scrolling list of every prediction to a rail

        Parameters:
            column (QVBoxLayout of the rail)

        Returns:
            none
        """

        # Heading with the column names
        column.addWidget(make_label('PREDICTIONS', 'mutedDark'))
        heading = make_label(LOG_HEADING, 'mutedDark')
        heading.setFont(QFont('Consolas', 9))
        heading.setContentsMargins(11, 0, 0, 0)
        column.addWidget(heading)

        # Read-only text box that keeps the newest lines
        log = QPlainTextEdit()
        log.setObjectName('predictionLog')
        log.setReadOnly(True)
        log.setMaximumBlockCount(LOG_LINES)
        log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        log.setFont(QFont('Consolas', 9))
        column.addWidget(log, 1)
        self.logs.append(log)

    # Define function to add a prediction to the logs
    def log_prediction(self, label, confidence, delay):
        """
        Group predictions in a row with the same label into one line:
        time range, label, how many times it was seen and average confidence

        Parameters:
            label (string class name)
            confidence (float)
            delay (float milliseconds, kept in the CSV log only)

        Returns:
            none
        """

        # Same label as the last line: extend that run, otherwise start a new one
        now = self.clock.text()
        run = self.log_run
        if run is not None and run['label'] == label:
            run['end'] = now
            run['count'] += 1
            run['total'] += confidence
            new_line = False
        else:
            run = self.log_run = {'label': label, 'start': now, 'end': now,
                                  'count': 1, 'total': confidence}
            new_line = True

        # Same line format as the History tab
        line = format_run(run)

        # Add a new line, or rewrite the last line in place
        for log in self.logs:
            if new_line:
                log.appendPlainText(line)
            else:
                cursor = log.textCursor()
                cursor.movePosition(QTextCursor.MoveOperation.End)
                cursor.movePosition(QTextCursor.MoveOperation.StartOfBlock,
                                    QTextCursor.MoveMode.KeepAnchor)
                cursor.insertText(line)

    # Define function to prepare the page for a new session
    def setup(self, session, name):
        """
        Reset the page for a guided workout or free play

        Parameters:
            session (Session)
            name (string workout name, or 'Free play')

        Returns:
            none
        """

        # Title, buttons and caption back to the start
        self.title.setText(name.upper())
        self.pause_button.setChecked(False)
        self.caption.setText('')
        self.model_text.setText('MODEL SEES  –')
        self.log_run = None
        for log in self.logs:
            log.clear()

        # Guided shows step segments and the guided rail
        clear_layout(self.segments)
        self.segment_bars = []
        if session.guided:
            for index, step in enumerate(session.workout.steps):
                bar = QWidget()
                bar.setFixedHeight(4)
                bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
                self.segments.addWidget(bar, 0, index)
                self.segments.addWidget(make_label(display_name(step.exercise), 'mutedDark'),
                                        1, index)
                self.segment_bars.append(bar)
            self.rail.setCurrentIndex(0)
            self.step_text.setText('')
        else:
            self.rail.setCurrentIndex(1)
            self.step_text.setText("Everything you do is logged")

    # Define function to show the pause state
    def on_pause(self, paused):
        """
        Relabel the pause button and pass the state on

        Parameters:
            paused (bool)

        Returns:
            none
        """

        # Switch the button text and tell the app
        self.pause_button.setText('Resume' if paused else 'Pause')
        self.pause_toggled.emit(paused)

    # Define function to show a camera frame
    def show_frame(self, image):
        """
        Scale a camera frame to fit the picture area

        Parameters:
            image (QImage)

        Returns:
            none
        """

        # Keep the aspect ratio while filling the space
        pixmap = QPixmap.fromImage(image).scaled(
            self.picture.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)

        # Draw the skeleton on top if it is switched on and recent
        fresh = time.monotonic() - self.pose_time < SKELETON_TIMEOUT
        if self.skeleton_button.isChecked() and fresh and self.pose_points is not None:
            self.draw_skeleton(pixmap, self.pose_points)
        self.picture.setPixmap(pixmap)

    # Define function to remember the latest landmarks
    def set_pose(self, points):
        """
        Store the newest landmarks for the overlay

        Parameters:
            points (array 33 x 4: x, y, z, visibility; zeros if no person)

        Returns:
            none
        """

        # Keep the landmarks and the time they arrived
        self.pose_points = points
        self.pose_time = time.monotonic()

    # Define function to draw the MediaPipe skeleton on a picture
    def draw_skeleton(self, pixmap, points):
        """
        Draw lines between visible joints and a dot on each joint

        Parameters:
            pixmap (QPixmap scaled camera picture to draw on)
            points (array 33 x 4 with x and y as fractions of the frame)

        Returns:
            none
        """

        # Joint positions in pixels, and which joints are clearly visible
        width, height = pixmap.width(), pixmap.height()
        position = [(x * width, y * height) for x, y in points[:, :2]]
        visible = points[:, 3] >= 0.5

        # Lines between pairs of visible joints
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(ACCENT_ON_DARK), 4))
        for start, end in SKELETON:
            if visible[start] and visible[end]:
                painter.drawLine(*map(round, position[start] + position[end]))

        # A white dot on each visible body joint
        painter.setPen(QPen(QColor('#FFFFFF'), 1))
        painter.setBrush(QColor('#FFFFFF'))
        for index in {joint for pair in SKELETON for joint in pair}:
            if visible[index]:
                x, y = position[index]
                painter.drawEllipse(round(x) - 4, round(y) - 4, 8, 8)
        painter.end()

    # Define function to show the latest prediction
    def show_prediction(self, label, confidence, delay):
        """
        Show what the model sees, how sure it is and the delay

        Parameters:
            label (string class name)
            confidence (float)
            delay (float milliseconds)

        Returns:
            none
        """

        # Every prediction goes in the on-screen log
        self.log_prediction(label, confidence, delay)

        # No person: tell the user what to do instead of showing a guess
        if label == 'NoPerson':
            self.model_text.setText('NO PERSON FOUND  ·  step back so your whole body is in frame')
            return

        # One line of text above the camera picture
        self.model_text.setText(f'MODEL SEES  {display_name(label).upper()}  '
                                f'{round(confidence * 100)}%   ·   {round(delay)} ms')

    # Define function to update the page from the session
    def refresh(self, session, elapsed, now):
        """
        Redraw the clock and the rail from the session state

        Parameters:
            session (Session)
            elapsed (float seconds since start, excluding pauses)
            now (float session clock in seconds)

        Returns:
            none
        """

        # Clock
        minutes, seconds = divmod(int(elapsed), 60)
        self.clock.setText(f'{minutes:02d}:{seconds:02d}')

        # Redraw the rail for the mode
        if session.guided:
            self.refresh_guided(session, now)
        else:
            self.refresh_free(session)

    # Define function to redraw the guided rail
    def refresh_guided(self, session, now):
        """
        Show the current step, its count and what comes next

        Parameters:
            session (Session)
            now (float session clock in seconds)

        Returns:
            none
        """

        # Nothing to show after the last step
        step = session.current_step
        if step is None:
            return
        steps = session.workout.steps
        index = session.step_index
        name = display_name(step.exercise)
        self.step_text.setText(f'Exercise {index + 1} of {len(steps)}')

        # Colour each segment: done, current, still to come
        for number, bar in enumerate(self.segment_bars):
            colour = DARK_TEXT if number < index else ACCENT_ON_DARK if number == index else DARK_LINE
            bar.setStyleSheet(f'background: {colour};')

        # Status text and colour for each state
        done = session.done_counts[index]
        status, colour = {WAITING: ('WAITING FOR YOU', DARK_MUTED),
                          COUNTING: ('COUNTING', ACCENT_ON_DARK),
                          WRONG: ('WRONG EXERCISE · PAUSED', WARNING),
                          RESTING: ('REST', DARK_MUTED)}[session.state]
        self.status.setText(status)
        self.status.setStyleSheet(f'color: {colour};')

        # Rest shows the countdown and the next exercise
        if session.state == RESTING:
            following = steps[index + 1]
            self.exercise.setText(f'NEXT: {display_name(following.exercise).upper()}')
            self.count.setText(str(max(0, math.ceil(session.rest_until - now))))
            self.target.setText('s rest')
            self.progress.setValue(0)
            self.hint.setText(f'{name} done, {done} of {step.reps}. '
                              f'Get ready for {display_name(following.exercise).lower()}.')
            upcoming = steps[index + 2:]
        else:
            self.exercise.setText(name.upper())
            self.count.setText(str(done))
            self.target.setText(f'/ {step.reps} reps')
            self.progress.setValue(round(100 * done / step.reps))
            upcoming = steps[index + 1:]
            self.hint.setText(self.hint_for(session, step))

        # Yellow bar while paused on the wrong exercise
        self.progress.setObjectName('paused' if session.state == WRONG else '')
        self.progress.style().unpolish(self.progress)
        self.progress.style().polish(self.progress)

        # Rebuild the next list
        clear_layout(self.next_list)
        for following in upcoming[:3]:
            row = QHBoxLayout()
            row.addWidget(make_label(display_name(following.exercise)))
            row.addStretch()
            row.addWidget(make_label(f'{following.reps} reps', 'mutedDark'))
            holder = QWidget()
            holder.setLayout(row)
            self.next_list.addWidget(holder)
        if not upcoming:
            self.next_list.addWidget(make_label('Last one', 'mutedDark'))

    # Define function to pick the hint text for the current state
    def hint_for(self, session, step):
        """
        Write the help line under the progress bar

        Parameters:
            session (Session)
            step (Step current step)

        Returns:
            hint string
        """

        # Wrong exercise explains the pause
        if session.state == WRONG:
            return (f'Reps paused. {display_name(session.stable_label)} are logged as extra. '
                    f'Switch back to {display_name(step.exercise).lower()}.')

        # Waiting explains how counting starts
        if session.state == WAITING:
            return 'Start whenever you are ready. Reps count as soon as the tracker sees them.'

        # Counting explains what a rep is
        return REP_HINTS.get(step.exercise, 'This exercise has no rep rule yet: use Mark done.')

    # Define function to redraw the free play rail
    def refresh_free(self, session):
        """
        Show reps and sets per exercise and the time split

        Parameters:
            session (Session)

        Returns:
            none
        """

        # Header row of the tally
        clear_layout(self.tally)
        for column, text in enumerate(('TALLY', 'REPS', 'SETS')):
            self.tally.addWidget(make_label(text, 'mutedDark'), 0, column)

        # One row per exercise the model knows, current one highlighted
        for row, exercise in enumerate(MODEL_CLASSES, start=1):
            counts = session.tally.get(exercise)
            live = exercise == session.stable_label
            name = make_label(display_name(exercise), None if counts else 'mutedDark')
            reps = make_label(str(counts['reps']) if counts else '–',
                              None if counts else 'mutedDark', display_font(15))
            sets = make_label(str(counts['sets']) if counts else '–', 'mutedDark')
            if live:
                name.setStyleSheet('font-weight: 700;')
                reps.setStyleSheet(f'color: {ACCENT_ON_DARK};')
            self.tally.addWidget(name, row, 0)
            self.tally.addWidget(reps, row, 1)
            self.tally.addWidget(sets, row, 2)
        self.tally.setColumnStretch(0, 1)

        # Active and resting times as minutes and seconds
        for label, value in ((self.active, session.active_time),
                             (self.resting, session.rest_time)):
            minutes, seconds = divmod(int(value), 60)
            label.setText(f'{minutes}:{seconds:02d}')
