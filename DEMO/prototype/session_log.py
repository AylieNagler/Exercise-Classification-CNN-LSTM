"""
Aylie Lapierre Nagler
Student #: 0439007
COMP-3704
Project 4 — AI Personal Trainer (prototype app)
2026-12-06
"""

import csv
import datetime
import glob
import json
import os

from workouts import display_name


# Folder for the session logs, next to this file
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')

# Column names above a grouped prediction log
LOG_HEADING = f'{"FROM-TO":<12}{"LABEL":<19}{"SEEN":>4}{"AVG":>6}'

# Columns of every log file
COLUMNS = ['time_s', 'clock', 'event', 'label', 'confidence', 'delay_ms',
           'trusted_label', 'state', 'step', 'step_exercise', 'step_done', 'step_target',
           'counted', 'note']


class SessionLogger:
    """
    Writes one CSV per session with every prediction, rep and coach line,
    together with what the session was doing at that moment
    """

    # Define function to set up the logger
    def __init__(self):
        """
        Start with no file open

        Parameters:
            none

        Returns:
            none
        """

        # No session yet
        self.file = None
        self.writer = None
        self.path = None

    # Define function to open a new log for a session
    def start(self, session_name):
        """
        Close any open log and start a new CSV file

        Parameters:
            session_name (string workout name or 'Free play')

        Returns:
            path string of the new log file
        """

        # Finish the previous log first
        self.close()

        # File name from the date, time and session name
        os.makedirs(LOG_DIR, exist_ok=True)
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        name = session_name.replace(' ', '_')
        self.path = os.path.join(LOG_DIR, f'{stamp}_{name}.csv')

        # Open it and write the header row
        self.file = open(self.path, 'w', newline='')
        self.writer = csv.DictWriter(self.file, fieldnames=COLUMNS)
        self.writer.writeheader()
        return self.path

    # Define function to write one row
    def log(self, session, now, event, label='', confidence='', delay='', counted='', note=''):
        """
        Write one event with the session's state at that moment

        Parameters:
            session (Session)
            now (float session clock in seconds)
            event (string 'prediction', 'rep', 'coach' or 'session')
            label (string class name for predictions and reps)
            confidence (float model confidence, predictions only)
            delay (float milliseconds, predictions only)
            counted (bool whether a rep was added to the tally, reps only)
            note (string extra text, e.g. the coach's line)

        Returns:
            none
        """

        # Nothing to do without an open log
        if self.writer is None:
            return

        # Current step of a guided workout, if any
        step = session.current_step
        index = session.step_index if session.guided else ''

        # One row, rounded so the file stays readable
        self.writer.writerow({
            'time_s': round(now, 2),
            'clock': datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'event': event,
            'label': label,
            'confidence': round(confidence, 4) if confidence != '' else '',
            'delay_ms': round(delay, 1) if delay != '' else '',
            'trusted_label': session.stable_label or '',
            'state': session.state,
            'step': index + 1 if step else '',
            'step_exercise': step.exercise if step else '',
            'step_done': session.done_counts[index] if step else '',
            'step_target': step.reps if step else '',
            'counted': counted,
            'note': note})

        # Write to disk right away so nothing is lost if the app closes
        self.file.flush()

    # Define function to save the session summary next to its log
    def save_summary(self, name, summary):
        """
        Write the summary as a JSON file with the same name as the CSV log,
        so the History tab can show past sessions

        Parameters:
            name (string workout name or 'Free play')
            summary (dict from Session.summary)

        Returns:
            none
        """

        # Nothing to do without a log
        if self.path is None:
            return

        # Same file name with .json instead of .csv
        with open(self.path[:-4] + '.json', 'w') as file:
            json.dump({'name': name, 'summary': summary}, file, indent=1)

    # Define function to close the log
    def close(self):
        """
        Close the open log file, if any

        Parameters:
            none

        Returns:
            none
        """

        # Close and forget the file
        if self.file is not None:
            self.file.close()
        self.file = None
        self.writer = None


# Define function to turn seconds into the session clock text
def clock_text(seconds):
    """
    Format seconds as minutes and seconds, like the live clock

    Parameters:
        seconds (float)

    Returns:
        string mm:ss
    """

    # Whole minutes and seconds
    minutes, seconds = divmod(int(seconds), 60)
    return f'{minutes:02d}:{seconds:02d}'


# Define function to format one run of the same prediction
def format_run(run):
    """
    Make one fixed-width log line: time range, label, times seen, average confidence

    Parameters:
        run (dict with label, start, end, count and total confidence)

    Returns:
        string line
    """

    # No confidence when nobody was in frame
    if run['label'] == 'NoPerson':
        name, average = 'No person', ''
    else:
        name = display_name(run['label'])
        average = f'{round(run["total"] / run["count"] * 100)}%'
    return f'{run["start"]}-{run["end"]} {name:<19}{run["count"]:>3}x{average:>6}'


# Define function to group a session's predictions into runs
def group_predictions(rows):
    """
    Join predictions in a row with the same label into one run each

    Parameters:
        rows (list of dicts read from a session log CSV)

    Returns:
        list of run dicts (label, start, end, count, total)
    """

    # Walk through the predictions, extending the run while the label holds
    runs = []
    for row in rows:
        if row['event'] != 'prediction':
            continue
        time = clock_text(float(row['time_s']))
        confidence = float(row['confidence'] or 0)
        if runs and runs[-1]['label'] == row['label']:
            runs[-1]['end'] = time
            runs[-1]['count'] += 1
            runs[-1]['total'] += confidence
        else:
            runs.append({'label': row['label'], 'start': time, 'end': time,
                         'count': 1, 'total': confidence})
    return runs


# Define function to load one past session
def load_session(path):
    """
    Read a session log and its saved summary, if there is one

    Parameters:
        path (string path of the session's CSV log)

    Returns:
        dict with path, name, started, duration, summary (or None) and runs
    """

    # Start time from the file name, e.g. 20261206_192059_Free_play.csv
    base = os.path.basename(path)[:-4]
    started = datetime.datetime.strptime(base[:15], '%Y%m%d_%H%M%S')

    # Every row of the log
    with open(path, newline='') as file:
        rows = list(csv.DictReader(file))

    # Name and summary from the JSON file when the session finished normally
    name, summary = base[16:].replace('_', ' '), None
    if os.path.exists(path[:-4] + '.json'):
        with open(path[:-4] + '.json') as file:
            saved = json.load(file)
        name, summary = saved['name'], saved['summary']

    # Length of the session: the summary's, or the last logged time
    if summary:
        duration = summary['duration']
    else:
        duration = float(rows[-1]['time_s']) if rows else 0.0
    return {'path': path, 'name': name, 'started': started, 'duration': duration,
            'summary': summary, 'runs': group_predictions(rows)}


# Define function to list every past session
def list_sessions():
    """
    Load all session logs in the logs folder, newest first

    Parameters:
        none

    Returns:
        list of session dicts from load_session
    """

    # Newest file names sort last, so reverse them
    paths = sorted(glob.glob(os.path.join(LOG_DIR, '*.csv')), reverse=True)
    return [load_session(path) for path in paths]
