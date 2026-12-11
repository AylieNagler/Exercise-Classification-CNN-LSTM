"""
Aylie Lapierre Nagler
Student #: 0439007
COMP-3704
Project 4 — AI Personal Trainer (prototype app)
2026-12-03
"""

import csv

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QFormLayout, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit,
                               QProgressBar, QPushButton, QScrollArea, QSlider,
                               QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from session_log import LOG_HEADING, format_run, list_sessions, load_session
from theme import display_font
from workouts import PRESETS, display_name


# Define function to make a label with an optional style name and font
def make_label(text, name=None, font=None, wrap=False):
    """
    Create a QLabel set up the way the pages use it

    Parameters:
        text (string label text)
        name (string object name for the style sheet, or None)
        font (QFont or None)
        wrap (bool allow line wrapping)

    Returns:
        QLabel
    """

    # Create the label and apply the options
    label = QLabel(text)
    if name:
        label.setObjectName(name)
    if font:
        label.setFont(font)
    label.setWordWrap(wrap)
    return label


# Define function to make a thin horizontal line
def make_rule(name='rule'):
    """
    Create a 1 px divider line

    Parameters:
        name (string style name: rule, ruleDark or ruleNight)

    Returns:
        QFrame
    """

    # A frame styled as a line by the style sheet
    line = QFrame()
    line.setObjectName(name)
    return line


# Define function to remove every item from a layout
def clear_layout(layout):
    """
    Delete all widgets in a layout so it can be rebuilt

    Parameters:
        layout (QLayout)

    Returns:
        none
    """

    # Take items out one by one, deleting widgets and emptying inner layouts
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget:
            widget.setParent(None)
            widget.deleteLater()
        elif item.layout():
            clear_layout(item.layout())


class Header(QWidget):
    """
    Top bar of the light screens: wordmark, tabs and system status
    """

    # Signal with the tab name that was clicked
    tab_clicked = Signal(str)

    # Define function to build the header
    def __init__(self):
        """
        Create the wordmark, the three tabs and the status text

        Parameters:
            none

        Returns:
            none
        """

        # Set up the bar
        super().__init__()
        self.setObjectName('header')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setFixedHeight(56)
        row = QHBoxLayout(self)
        row.setContentsMargins(32, 0, 32, 0)
        row.setSpacing(4)

        # Wordmark
        row.addWidget(make_label('PERSONAL TRAINER', font=display_font(17)))
        row.addSpacing(28)

        # One checkable button per tab
        self.tabs = {}
        for name in ('Train', 'History', 'Settings'):
            button = QPushButton(name)
            button.setObjectName('tab')
            button.setCheckable(True)
            button.setFixedHeight(56)
            button.clicked.connect(lambda _, tab=name: self.tab_clicked.emit(tab))
            row.addWidget(button)
            self.tabs[name] = button

        # Status text on the right
        row.addStretch()
        self.status = make_label('', 'muted')
        row.addWidget(self.status)

    # Define function to show which tab is open
    def select(self, name):
        """
        Check the named tab and uncheck the others

        Parameters:
            name (string tab name)

        Returns:
            none
        """

        # Only the chosen tab stays checked
        for tab, button in self.tabs.items():
            button.setChecked(tab == name)


class HomePage(QWidget):
    """
    Train tab: list of guided workouts and the free play button
    """

    # Signals for the two ways to start
    workout_chosen = Signal(object)
    free_play = Signal()

    # Define function to build the home page
    def __init__(self):
        """
        Create the guided workout list and the free play panel

        Parameters:
            none

        Returns:
            none
        """

        # Set up the page with two columns
        super().__init__()
        self.setObjectName('lightPage')
        columns = QHBoxLayout(self)
        columns.setContentsMargins(48, 40, 48, 40)
        columns.setSpacing(48)

        # Left column: heading, intro and one row per preset
        left = QVBoxLayout()
        left.setSpacing(6)
        left.addWidget(make_label('GUIDED WORKOUT', font=display_font(32)))
        left.addWidget(make_label('Pick a circuit. Each exercise is called out in order, '
                                  'and the trainer waits until it sees you doing it '
                                  'before it counts.', 'muted', wrap=True))
        left.addSpacing(16)
        left.addWidget(make_rule())
        for workout in PRESETS:
            left.addWidget(self.make_workout_row(workout))
        left.addStretch()
        columns.addLayout(left, 1)

        # Right column: free play
        right = QVBoxLayout()
        right.setSpacing(6)
        right.addWidget(make_label('FREE PLAY', font=display_font(32)))
        right.addWidget(make_label('No plan. Do any exercise in any order. Each one is '
                                   'recognised and added to a running tally.', 'muted',
                                   wrap=True))
        right.addSpacing(16)
        start = QPushButton('Start free play')
        start.setObjectName('secondary')
        start.setFixedHeight(52)
        start.clicked.connect(self.free_play)
        right.addWidget(start)
        right.addStretch()

        # Tip at the bottom of the right column
        right.addWidget(make_rule())
        right.addWidget(make_label('Stand 2–3 m back so your whole body is in frame. '
                                   'Good light helps.', 'muted', wrap=True))
        container = QWidget()
        container.setLayout(right)
        container.setFixedWidth(360)
        columns.addWidget(container)

    # Define function to make one clickable workout row
    def make_workout_row(self, workout):
        """
        Create a full-width button describing one workout

        Parameters:
            workout (Workout)

        Returns:
            QPushButton
        """

        # Summarise the workout in two lines
        names = ', '.join(display_name(step.exercise) for step in workout.steps)
        reps = sum(step.reps for step in workout.steps)
        text = f'{workout.name}   ·   {len(workout.steps)} exercises   ·   {reps} reps\n{names}'

        # Button that opens the preview
        button = QPushButton(text)
        button.setObjectName('row')
        button.setMinimumHeight(64)
        button.clicked.connect(lambda: self.workout_chosen.emit(workout))
        return button


class PreviewPage(QWidget):
    """
    Workout preview: the steps, targets and options before starting
    """

    # Signals for going back and starting
    back = Signal()
    start = Signal(object)

    # Define function to build the preview page
    def __init__(self, settings):
        """
        Create the step table and the options column

        Parameters:
            settings (SettingsPage holding the shared options)

        Returns:
            none
        """

        # Set up the page
        super().__init__()
        self.setObjectName('lightPage')
        self.settings = settings
        self.workout = None
        page = QVBoxLayout(self)
        page.setContentsMargins(48, 24, 48, 40)

        # Back link
        back = QPushButton('← Guided workouts')
        back.setObjectName('link')
        back.clicked.connect(self.back)
        page.addWidget(back, alignment=Qt.AlignmentFlag.AlignLeft)

        # Two columns: steps on the left, options on the right
        columns = QHBoxLayout()
        columns.setSpacing(48)
        page.addLayout(columns, 1)

        # Left: title, description and step table
        left = QVBoxLayout()
        left.setSpacing(6)
        self.title = make_label('', font=display_font(38))
        self.description = make_label('', 'muted')
        self.table = QGridLayout()
        self.table.setHorizontalSpacing(16)
        self.table.setVerticalSpacing(12)
        left.addWidget(self.title)
        left.addWidget(self.description)
        left.addSpacing(16)
        left.addLayout(self.table)
        left.addStretch()
        columns.addLayout(left, 1)

        # Right: totals, options and start button
        right = QVBoxLayout()
        right.setSpacing(14)
        self.totals = make_label('', wrap=True)
        right.addWidget(self.totals)
        right.addWidget(make_rule())
        self.voice = QCheckBox('Voice coach')
        self.pause = QCheckBox('Pause if I do the wrong exercise')
        right.addWidget(self.voice)
        right.addWidget(self.pause)
        right.addStretch()
        start = QPushButton('Start workout')
        start.setObjectName('primary')
        start.setFixedHeight(56)
        start.clicked.connect(self.on_start)
        right.addWidget(start)
        container = QWidget()
        container.setLayout(right)
        container.setFixedWidth(320)
        columns.addWidget(container)

    # Define function to fill the page with a workout
    def set_workout(self, workout):
        """
        Show a workout's steps, totals and the current options

        Parameters:
            workout (Workout)

        Returns:
            none
        """

        # Title and description
        self.workout = workout
        self.title.setText(workout.name.upper())
        self.description.setText(workout.description)

        # Rebuild the table: header row, rule, then one row per step
        clear_layout(self.table)
        for column, text in enumerate(('#', 'EXERCISE', 'REPS', 'REST AFTER')):
            self.table.addWidget(make_label(text, 'columnHead'), 0, column)
        self.table.addWidget(make_rule('ruleDark'), 1, 0, 1, 4)
        for number, step in enumerate(workout.steps, start=1):
            row = number * 2
            rest = f'{step.rest} s' if step.rest else 'End'
            self.table.addWidget(make_label(str(number), 'muted', display_font(16)), row, 0)
            self.table.addWidget(make_label(display_name(step.exercise)), row, 1)
            self.table.addWidget(make_label(str(step.reps), font=display_font(18)), row, 2)
            self.table.addWidget(make_label(rest, 'muted'), row, 3)
            self.table.addWidget(make_rule(), row + 1, 0, 1, 4)
        self.table.setColumnStretch(1, 1)

        # Totals and the options from Settings
        reps = sum(step.reps for step in workout.steps)
        self.totals.setText(f'<b>{len(workout.steps)}</b> exercises · <b>{reps}</b> reps'
                            '<br>Reps counted by pose tracking')
        self.voice.setChecked(self.settings.voice.isChecked())
        self.pause.setChecked(self.settings.pause.isChecked())

    # Define function to start the shown workout
    def on_start(self):
        """
        Save the options back to Settings and ask the app to start

        Parameters:
            none

        Returns:
            none
        """

        # Keep the options in sync with Settings, then start
        self.settings.voice.setChecked(self.voice.isChecked())
        self.settings.pause.setChecked(self.pause.isChecked())
        self.start.emit(self.workout)


# Define function to describe how a session went in a few words
def result_text(summary):
    """
    Plan progress for guided workouts, total reps for free play

    Parameters:
        summary (dict from Session.summary, or None)

    Returns:
        string such as '3 OF 5 COMPLETE' or '42 REPS'
    """

    # Old logs from before summaries were saved
    if summary is None:
        return 'NO SUMMARY SAVED'
    if summary['planned']:
        return f"{summary['complete']} OF {len(summary['rows'])} COMPLETE"
    return f"{summary['total_reps']} REPS"


# Define function to describe when a session happened and how long it took
def when_text(started, duration):
    """
    Date, start time and length of a session

    Parameters:
        started (datetime)
        duration (float seconds)

    Returns:
        string such as 'Sun Dec 6, 7:50 PM · 2 min 10 s'
    """

    # Date and 12-hour time without a leading zero, then the length
    minutes, seconds = divmod(int(duration), 60)
    hour = started.strftime('%I:%M %p').lstrip('0')
    return f'{started:%a %b} {started.day}, {hour}  ·  {minutes} min {seconds} s'


class HistoryPage(QWidget):
    """
    History tab: a list of past sessions, and one session's summary and
    prediction log when a row is clicked
    """

    # Define function to build the history page
    def __init__(self):
        """
        Create the session list and the session detail page

        Parameters:
            none

        Returns:
            none
        """

        # Two views stacked: the list and one session
        super().__init__()
        self.views = QStackedWidget()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.views)

        # List of sessions inside a scroll area
        list_page = QWidget()
        list_page.setObjectName('lightPage')
        column = QVBoxLayout(list_page)
        column.setContentsMargins(48, 40, 48, 40)
        column.setSpacing(6)
        column.addWidget(make_label('HISTORY', font=display_font(32)))
        column.addWidget(make_label('Every session you have done, newest first. '
                                    'Click one to see its summary and prediction log.',
                                    'muted', wrap=True))
        column.addSpacing(16)
        column.addWidget(make_rule())
        self.rows = QVBoxLayout()
        self.rows.setSpacing(0)
        column.addLayout(self.rows)
        column.addStretch()
        self.views.addWidget(make_scroll(list_page))

        # One session's details, with a link back to the list
        self.detail = SummaryPage()
        self.detail.back.connect(self.show_list)
        self.views.addWidget(self.detail)

    # Define function to show the list of sessions
    def show_list(self):
        """
        Reload the logs folder and show one row per session

        Parameters:
            none

        Returns:
            none
        """

        # Rebuild the rows from the logs on disk
        clear_layout(self.rows)
        sessions = list_sessions()
        if not sessions:
            self.rows.addWidget(make_label('No sessions yet.', 'muted'))
        for session in sessions:
            self.rows.addWidget(self.make_session_row(session))
        self.views.setCurrentIndex(0)

    # Define function to make one clickable session row
    def make_session_row(self, session):
        """
        Create a full-width button for one past session

        Parameters:
            session (dict from load_session)

        Returns:
            QPushButton
        """

        # Name and result on the first line, date and length on the second
        text = (f"{session['name']}   ·   {result_text(session['summary']).capitalize()}\n"
                f"{when_text(session['started'], session['duration'])}")
        button = QPushButton(text)
        button.setObjectName('row')
        button.setMinimumHeight(64)
        button.clicked.connect(lambda: self.show_session(session['path']))
        return button

    # Define function to show one session
    def show_session(self, path):
        """
        Open the summary and prediction log of one session

        Parameters:
            path (string path of the session's CSV log)

        Returns:
            none
        """

        # Load it fresh from disk and show the detail view
        self.detail.set_session(load_session(path))
        self.views.setCurrentIndex(1)


# Define function to put a page inside a scroll area
def make_scroll(page):
    """
    Wrap a page so it scrolls when the window is too short

    Parameters:
        page (QWidget)

    Returns:
        QScrollArea
    """

    # Borderless scroll area that resizes the page to its width
    scroll = QScrollArea()
    scroll.setObjectName('lightScroll')
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidget(page)
    return scroll


class SummaryPage(QWidget):
    """
    One session from the History tab: the result compared against its plan,
    then every prediction grouped by label
    """

    # Signals to go back to the list and to repeat the workout (by name)
    back = Signal()
    again = Signal(str)

    # Define function to build the summary page
    def __init__(self):
        """
        Create the heading, stats row, results table and prediction log

        Parameters:
            none

        Returns:
            none
        """

        # Set up the page inside a scroll area
        super().__init__()
        self.summary = None
        self.name = ''
        content = QWidget()
        content.setObjectName('lightPage')
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(make_scroll(content))
        page = QVBoxLayout(content)
        page.setContentsMargins(48, 24, 48, 32)

        # Link back to the list of sessions
        back = QPushButton('←  All sessions')
        back.setObjectName('link')
        back.clicked.connect(self.back)
        page.addWidget(back, 0, Qt.AlignmentFlag.AlignLeft)
        page.addSpacing(8)

        # Heading row with buttons
        top = QHBoxLayout()
        titles = QVBoxLayout()
        self.meta = make_label('', 'muted')
        self.title = make_label('', font=display_font(36))
        titles.addWidget(self.meta)
        titles.addWidget(self.title)
        top.addLayout(titles, 1)
        self.save = QPushButton('Save log (CSV)')
        self.save.setObjectName('secondary')
        self.save.setFixedHeight(44)
        self.save.clicked.connect(self.save_csv)
        self.repeat = QPushButton('Do it again')
        self.repeat.setObjectName('primary')
        self.repeat.setFixedHeight(44)
        self.repeat.clicked.connect(lambda: self.again.emit(self.name))
        top.addWidget(self.save)
        top.addWidget(self.repeat)
        page.addLayout(top)
        page.addSpacing(16)

        # Stats row between two rules
        page.addWidget(make_rule())
        self.stats = QHBoxLayout()
        page.addLayout(self.stats)
        page.addWidget(make_rule())
        page.addSpacing(16)

        # Results table
        self.table = QGridLayout()
        self.table.setHorizontalSpacing(16)
        page.addLayout(self.table)
        page.addSpacing(32)

        # Prediction log: one line per run of the same label
        page.addWidget(make_label('PREDICTIONS', 'columnHead'))
        heading = make_label(LOG_HEADING, 'muted')
        heading.setFont(QFont('Consolas', 10))
        heading.setContentsMargins(11, 0, 0, 0)
        page.addWidget(heading)
        self.log = QPlainTextEdit()
        self.log.setObjectName('historyLog')
        self.log.setReadOnly(True)
        self.log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.log.setFont(QFont('Consolas', 10))
        self.log.setMinimumHeight(320)
        page.addWidget(self.log, 1)

    # Define function to show one past session
    def set_session(self, session):
        """
        Fill the page from a session loaded from the logs folder

        Parameters:
            session (dict from load_session)

        Returns:
            none
        """

        # Heading: name, result, date and length
        self.summary = session['summary']
        self.name = session['name']
        self.meta.setText(when_text(session['started'], session['duration']))
        self.title.setText(f"{self.name.upper()} · {result_text(self.summary)}")

        # Saving the results needs a summary; repeating needs only the name
        self.save.setVisible(self.summary is not None)

        # Stats and results, or a note for logs without a summary
        clear_layout(self.stats)
        clear_layout(self.table)
        if self.summary:
            self.fill_stats(self.summary)
            self.fill_table(self.summary)
        else:
            self.stats.addWidget(make_label('This session was logged before summaries were '
                                            'saved, or the app closed before it ended, so only '
                                            'its predictions are shown.', 'muted', wrap=True))

        # Every prediction, grouped by label
        lines = [format_run(run) for run in session['runs']]
        self.log.setPlainText('\n'.join(lines) or 'No predictions were logged.')

    # Define function to fill the stats row
    def fill_stats(self, summary):
        """
        Show plan completed, total reps, active time and average confidence

        Parameters:
            summary (dict from Session.summary)

        Returns:
            none
        """

        # One block per number
        average = summary['average_confidence']
        plan = (f"{round(100 * summary['done'] / summary['planned'])}%"
                if summary['planned'] else '–')
        for key, value in (('Plan completed', plan),
                           ('Total reps', str(summary['total_reps'])),
                           ('Active time', f"{int(summary['active_time'])} s"),
                           ('Average confidence',
                            f'{round(100 * average)}%' if average else '–')):
            block = QVBoxLayout()
            block.addWidget(make_label(key, 'muted'))
            block.addWidget(make_label(value, font=display_font(26)))
            self.stats.addLayout(block, 1)

    # Define function to fill the results table
    def fill_table(self, summary):
        """
        Show a header, then planned rows, then extras

        Parameters:
            summary (dict from Session.summary)

        Returns:
            none
        """

        # Header and rule
        for column, text in enumerate(('EXERCISE', 'PLAN', 'DONE', '', 'RESULT')):
            self.table.addWidget(make_label(text, 'columnHead'), 0, column)
        self.table.addWidget(make_rule('ruleDark'), 1, 0, 1, 5)

        # Planned rows, then extras
        rows = [(row['exercise'], row['plan'], row['done']) for row in summary['rows']]
        rows += [(exercise, None, count) for exercise, count in summary['extras'].items()]
        for index, (exercise, plan, done) in enumerate(rows):
            self.add_result_row(index * 2 + 2, exercise, plan, done)
        self.table.setColumnStretch(0, 1)

    # Define function to add one row to the results table
    def add_result_row(self, row, exercise, plan, done):
        """
        Show one exercise's plan, count, bar and result

        Parameters:
            row (int grid row)
            exercise (string class name)
            plan (int planned reps, or None for extras and free play)
            done (int reps counted)

        Returns:
            none
        """

        # Work out the result text and bar value
        if plan is None:
            result, percent = 'Extra' if self.summary['planned'] else 'Logged', 100
        elif done >= plan:
            result, percent = 'Complete', 100
        elif done == 0:
            result, percent = 'Skipped', 0
        else:
            percent = round(100 * done / plan)
            result = f'Partial, {percent}%'

        # Progress bar for the row
        bar = QProgressBar()
        bar.setObjectName('light')
        bar.setTextVisible(False)
        bar.setValue(percent)
        bar.setFixedWidth(200)

        # Place the cells and a rule under them
        self.table.addWidget(make_label(display_name(exercise)), row, 0)
        self.table.addWidget(make_label(str(plan) if plan else '–', 'muted'), row, 1)
        self.table.addWidget(make_label(str(done)), row, 2)
        self.table.addWidget(bar, row, 3)
        self.table.addWidget(make_label(result), row, 4)
        self.table.addWidget(make_rule(), row + 1, 0, 1, 5)

    # Define function to save the summary as a CSV file
    def save_csv(self):
        """
        Ask for a file name and write one line per exercise

        Parameters:
            none

        Returns:
            none
        """

        # Ask where to save; stop if cancelled
        path, _ = QFileDialog.getSaveFileName(self, 'Save log', 'workout_log.csv',
                                              'CSV files (*.csv)')
        if not path:
            return

        # Write the planned rows and the extras
        with open(path, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['exercise', 'plan', 'done'])
            for row in self.summary['rows']:
                writer.writerow([row['exercise'], row['plan'] or '', row['done']])
            for exercise, count in self.summary['extras'].items():
                writer.writerow([exercise, '', count])


class SettingsPage(QWidget):
    """
    Settings tab: model confidence, voice and wrong-exercise options
    """

    # Define function to build the settings page
    def __init__(self):
        """
        Create the settings form with its default values

        Parameters:
            none

        Returns:
            none
        """

        # Set up the page
        super().__init__()
        self.setObjectName('lightPage')
        page = QVBoxLayout(self)
        page.setContentsMargins(48, 40, 48, 40)
        page.addWidget(make_label('SETTINGS', font=display_font(32)))
        page.addSpacing(16)
        form = QFormLayout()
        form.setVerticalSpacing(18)
        page.addLayout(form)
        page.addStretch()

        # Confidence threshold slider with a live value label
        self.threshold = QSlider(Qt.Orientation.Horizontal)
        self.threshold.setRange(50, 99)
        self.threshold.setValue(85)
        self.threshold.setFixedWidth(280)
        threshold_label = make_label('85%')
        self.threshold.valueChanged.connect(lambda value: threshold_label.setText(f'{value}%'))
        threshold_row = QHBoxLayout()
        threshold_row.addWidget(self.threshold)
        threshold_row.addWidget(threshold_label)
        form.addRow('Confidence needed', threshold_row)

        # Predictions in a row needed before the label is trusted
        self.stable = QSpinBox()
        self.stable.setRange(1, 5)
        self.stable.setValue(2)
        form.addRow('Predictions in a row', self.stable)

        # Voice and wrong-exercise options
        self.voice = QCheckBox('Voice coach')
        self.voice.setChecked(True)
        self.pause = QCheckBox('Pause guided workouts on the wrong exercise')
        form.addRow('', self.voice)
        form.addRow('', self.pause)
