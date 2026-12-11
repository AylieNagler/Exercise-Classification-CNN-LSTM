"""
Aylie Lapierre Nagler
Student #: 0439007
COMP-3704
Project 4 — AI Personal Trainer (prototype app)
2026-12-03
"""

from collections import deque


# Session states shown on the live screen
WAITING = 'waiting'
COUNTING = 'counting'
WRONG = 'wrong'
RESTING = 'resting'
FREE = 'free'
DONE = 'done'

# Seconds without a confident prediction before the stable label is dropped
LABEL_TIMEOUT = 4.0

# Seconds between reps before free play starts a new set
SET_GAP = 8.0

# Seconds after a rep that still count as active time
ACTIVE_WINDOW = 4.0


class Session:
    """
    Tally of one workout session: turns model predictions and pose reps
    into step progress (guided) or per-exercise counts (free play)
    """

    # Define function to set up a new session
    def __init__(self, workout=None, threshold=0.85, stable_count=2,
                 pause_on_wrong=False, idle_prompt=10.0):
        """
        Create a session in guided mode (with a workout) or free play

        Parameters:
            workout (Workout, or None for free play)
            threshold (float minimum confidence a prediction must reach)
            stable_count (int confident predictions in a row to trust a label)
            pause_on_wrong (bool stop counting while the wrong exercise is seen)
            idle_prompt (float seconds of waiting before the coach nudges)

        Returns:
            none
        """

        # Store the settings
        self.workout = workout
        self.threshold = threshold
        self.stable_count = stable_count
        self.pause_on_wrong = pause_on_wrong
        self.idle_prompt = idle_prompt

        # Recent confident labels, used to decide the stable label
        self.recent_labels = deque(maxlen=stable_count)
        self.stable_label = None
        self.last_confident_time = 0.0
        self.confidences = []

        # Guided progress: one done count per step
        self.step_index = 0
        self.done_counts = [0] * len(workout.steps) if workout else []
        self.rest_until = 0.0
        self.waiting_since = 0.0

        # Free play tally: exercise -> {'reps': n, 'sets': n}
        self.tally = {}
        self.extras = {}
        self.set_reps = 0
        self.last_rep_exercise = None
        self.last_rep_time = -100.0
        self.last_set_rep_time = -100.0

        # Time split into active and resting
        self.active_time = 0.0
        self.rest_time = 0.0
        self.last_tick = 0.0
        self.end_time = 0.0

        # Start in the right state for the mode
        self.state = WAITING if workout else FREE

    # Define function to tell whether this is a guided session
    @property
    def guided(self):
        """
        Check whether the session follows a workout

        Parameters:
            none

        Returns:
            True for guided mode, False for free play
        """

        # Guided sessions always have a workout
        return self.workout is not None

    # Define function to get the step being worked on
    @property
    def current_step(self):
        """
        Get the current step of a guided workout

        Parameters:
            none

        Returns:
            Step, or None in free play or after the last step
        """

        # No step in free play or once finished
        if not self.guided or self.step_index >= len(self.workout.steps):
            return None

        # Return the step at the current index
        return self.workout.steps[self.step_index]

    # Define function to start the session clock
    def start(self, now):
        """
        Start the session and announce the first exercise

        Parameters:
            now (float session clock in seconds)

        Returns:
            list of event tuples (kind, data)
        """

        # Reset the clocks to the start time
        self.last_tick = now
        self.waiting_since = now

        # Announce the first step in guided mode
        if self.guided:
            return [('start', {'step': self.current_step})]

        # Free play just announces the start
        return [('start', {'step': None})]

    # Define function to take in one model prediction
    def on_prediction(self, label, confidence, now):
        """
        Update the stable label from a model prediction

        Parameters:
            label (string predicted class name)
            confidence (float probability of that class)
            now (float session clock in seconds)

        Returns:
            list of event tuples (kind, data)
        """

        # Ignore predictions under the threshold
        if confidence < self.threshold or self.state == DONE:
            return []

        # Remember the confident prediction
        self.last_confident_time = now
        self.confidences.append(confidence)
        self.recent_labels.append(label)

        # Wait until enough predictions in a row agree
        agreed = (len(self.recent_labels) == self.stable_count
                  and len(set(self.recent_labels)) == 1)
        if not agreed or label == self.stable_label:
            return []

        # The model has settled on a new exercise
        self.stable_label = label
        return self._label_changed(now)

    # Define function to react when the stable label changes
    def _label_changed(self, now):
        """
        Move between waiting, counting and wrong when the label changes

        Parameters:
            now (float session clock in seconds)

        Returns:
            list of event tuples (kind, data)
        """

        # Free play announces the new exercise (but not "no exercise")
        if not self.guided:
            if self.stable_label == 'NoAction':
                return []
            return [('detected', {'exercise': self.stable_label})]

        # Nothing changes while resting
        if self.state == RESTING:
            return []

        # The expected exercise: start or resume counting
        expected = self.current_step.exercise
        if self.stable_label == expected:
            self.state = COUNTING
            return [('detected', {'exercise': expected})]

        # NoAction is not a wrong exercise
        if self.stable_label == 'NoAction':
            return []

        # A different exercise: pause only if the setting is on
        if self.pause_on_wrong:
            self.state = WRONG
        return [('wrong', {'seen': self.stable_label, 'expected': expected})]

    # Define function to take in one rep from the pose counter
    def on_rep(self, exercise, now):
        """
        Credit a rep to the right exercise and update progress

        Parameters:
            exercise (string class name the pose counter counted)
            now (float session clock in seconds)

        Returns:
            list of event tuples (kind, data)
        """

        # No reps count while resting or after the end
        if self.state in (RESTING, DONE):
            return []

        # Free play credits the rep to the trusted label only
        if not self.guided:
            if exercise != self.stable_label:
                return []
            self.last_rep_time = now
            return self._count_free_rep(exercise, now)

        # Guided: reps of the expected exercise count unless paused on a wrong one
        expected = self.current_step.exercise
        if exercise == expected and self.state != WRONG:
            self.last_rep_time = now
            return self._count_step_rep(now)

        # Reps of the exercise the model sees instead are logged as extra
        if exercise == self.stable_label and exercise != expected:
            self.last_rep_time = now
            self.extras[exercise] = self.extras.get(exercise, 0) + 1
            return [('extra', {'exercise': exercise})]
        return []

    # Define function to count a rep toward the current step
    def _count_step_rep(self, now):
        """
        Add a rep to the current step and finish it when the target is met

        Parameters:
            now (float session clock in seconds)

        Returns:
            list of event tuples (kind, data)
        """

        # Add the rep and switch to counting
        step = self.current_step
        self.done_counts[self.step_index] += 1
        self.state = COUNTING
        done = self.done_counts[self.step_index]
        events = [('rep', {'count': done, 'remaining': step.reps - done})]

        # Finish the step once the target is reached
        if done >= step.reps:
            events += self._finish_step(now)
        return events

    # Define function to count a rep in free play
    def _count_free_rep(self, exercise, now):
        """
        Add a rep to the free play tally, starting a new set when needed

        Parameters:
            exercise (string class name)
            now (float session clock in seconds)

        Returns:
            list of event tuples (kind, data)
        """

        # Get the tally row for this exercise
        row = self.tally.setdefault(exercise, {'reps': 0, 'sets': 0})

        # A new exercise or a long gap starts a new set
        new_set = (exercise != self.last_rep_exercise
                   or now - self.last_set_rep_time > SET_GAP)
        if new_set:
            row['sets'] += 1
            self.set_reps = 0

        # Add the rep
        row['reps'] += 1
        self.set_reps += 1
        self.last_rep_exercise = exercise
        self.last_set_rep_time = now
        return [('rep', {'count': self.set_reps, 'remaining': None,
                         'set': row['sets'], 'exercise': exercise})]

    # Define function to close the current step
    def _finish_step(self, now):
        """
        End the current step and start the rest, or end the workout

        Parameters:
            now (float session clock in seconds)

        Returns:
            list of event tuples (kind, data)
        """

        # The last step ends the workout
        step = self.current_step
        if self.step_index == len(self.workout.steps) - 1:
            return self.finish(now)

        # Otherwise rest before the next step
        next_step = self.workout.steps[self.step_index + 1]
        self.state = RESTING
        self.rest_until = now + step.rest
        return [('step_done', {'next': next_step, 'rest': step.rest})]

    # Define function to move to the next step
    def _next_step(self, now):
        """
        Advance to the next step and wait for it

        Parameters:
            now (float session clock in seconds)

        Returns:
            list of event tuples (kind, data)
        """

        # Move the index and wait for the new exercise
        self.step_index += 1
        self.state = WAITING
        self.waiting_since = now
        self.recent_labels.clear()
        self.stable_label = None
        return [('rest_over', {'step': self.current_step})]

    # Define function to advance timers
    def tick(self, now):
        """
        Update active and rest time, end rests and nudge an idle user

        Parameters:
            now (float session clock in seconds)

        Returns:
            list of event tuples (kind, data)
        """

        # Nothing to do once finished
        if self.state == DONE:
            return []

        # Split the time since the last tick into active or resting
        elapsed = now - self.last_tick
        self.last_tick = now
        if now - self.last_rep_time <= ACTIVE_WINDOW:
            self.active_time += elapsed
        else:
            self.rest_time += elapsed

        # Forget the stable label if the model has gone quiet
        if now - self.last_confident_time > LABEL_TIMEOUT:
            self.stable_label = None
            self.recent_labels.clear()

        # End the rest when its time is up
        if self.state == RESTING and now >= self.rest_until:
            return self._next_step(now)

        # Nudge the user after waiting too long
        if self.state == WAITING and now - self.waiting_since >= self.idle_prompt:
            self.waiting_since = now
            return [('idle', {'step': self.current_step})]
        return []

    # Define function to skip the current step
    def skip_step(self, now):
        """
        Leave the current step as it is and move on

        Parameters:
            now (float session clock in seconds)

        Returns:
            list of event tuples (kind, data)
        """

        # Only guided steps can be skipped
        if not self.guided or self.state == DONE:
            return []

        # The last step ends the workout
        if self.step_index == len(self.workout.steps) - 1:
            return self.finish(now)

        # Otherwise go straight to the next step
        return self._next_step(now)

    # Define function to mark the current step as done
    def mark_done(self, now):
        """
        Fill the current step to its target and finish it

        Parameters:
            now (float session clock in seconds)

        Returns:
            list of event tuples (kind, data)
        """

        # Only guided steps that are not resting can be marked
        if not self.guided or self.state in (RESTING, DONE):
            return []

        # Set the count to the target and finish the step
        self.done_counts[self.step_index] = self.current_step.reps
        return self._finish_step(now)

    # Define function to end the session
    def finish(self, now):
        """
        End the session

        Parameters:
            now (float session clock in seconds)

        Returns:
            list of event tuples (kind, data)
        """

        # Do nothing if already finished
        if self.state == DONE:
            return []

        # Stop the session and report the summary
        self.state = DONE
        self.end_time = now
        return [('finished', {'summary': self.summary()})]

    # Define function to build the end-of-session summary
    def summary(self):
        """
        Compare what was done against the plan

        Parameters:
            none

        Returns:
            dict with rows, extras, totals and averages
        """

        # One row per planned step, or per exercise in free play
        rows = []
        if self.guided:
            for step, done in zip(self.workout.steps, self.done_counts):
                rows.append({'exercise': step.exercise, 'plan': step.reps,
                             'done': min(done, step.reps)})
        else:
            for exercise, row in self.tally.items():
                rows.append({'exercise': exercise, 'plan': None,
                             'done': row['reps'], 'sets': row['sets']})

        # Totals across all rows and extras
        planned = sum(row['plan'] or 0 for row in rows)
        done = sum(row['done'] for row in rows)
        extra = sum(self.extras.values())

        # Average confidence of the confident predictions
        average = (sum(self.confidences) / len(self.confidences)
                   if self.confidences else None)

        # Count steps that reached their target
        complete = sum(1 for row in rows if row['plan'] and row['done'] >= row['plan'])

        return {'rows': rows, 'extras': dict(self.extras),
                'planned': planned, 'done': done, 'total_reps': done + extra,
                'complete': complete, 'average_confidence': average,
                'active_time': self.active_time, 'rest_time': self.rest_time,
                'duration': self.end_time}
