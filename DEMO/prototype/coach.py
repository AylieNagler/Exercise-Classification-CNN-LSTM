"""
Aylie Lapierre Nagler
Student #: 0439007
COMP-3704
Project 4 — AI Personal Trainer (prototype app)
2026-12-06
"""

import hashlib
import os
import queue
import random
import urllib.request
import wave

from PySide6.QtCore import QObject, QThread, QUrl, Signal

from workouts import display_name


# Neural voice for the coach (Piper); others: en_US-amy-medium, en_US-hfc_female-medium
DEFAULT_VOICE = 'en_US-lessac-medium'

# Where the voice model and the spoken lines are kept
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
CACHE_DIR = os.path.join(MODELS_DIR, 'voice_cache')

# Slightly faster than the voice's normal pace, like a coach (below 1 is faster)
SPEED = 0.9

# Rep numbers made ahead of time so counting never waits
PREMADE_COUNTS = 30


# Define function to turn a session event into a spoken line
def line_for(kind, data):
    """
    Write what the coach says for one session event

    Parameters:
        kind (string event kind from Session)
        data (dict event details)

    Returns:
        line to speak, or None to stay quiet
    """

    # Start of the session
    if kind == 'start':
        step = data['step']
        if step is None:
            return "Free play. Do any exercise and I'll count it."
        return random.choice([
            f"Let's go. First up: {step.reps} {display_name(step.exercise).lower()}.",
            f"Alright, let's get started. {step.reps} {display_name(step.exercise).lower()} first."])

    # The model recognised the exercise
    if kind == 'detected':
        name = display_name(data['exercise'])
        return random.choice([f"{name}. I see you.", f"{name}. Nice.", f"Got it, {name.lower()}."])

    # A rep was counted
    if kind == 'rep':
        count, remaining = data['count'], data['remaining']
        if remaining is None or remaining > 3:
            # Halfway through a step gets a little push
            if remaining is not None and count == remaining:
                return f"{count}. Halfway there."
            return str(count)
        if remaining == 0:
            return None
        return f"{count}. {remaining} more."

    # The wrong exercise was seen
    if kind == 'wrong':
        return (f"That looks like {display_name(data['seen']).lower()}. "
                f"We're on {display_name(data['expected']).lower()}.")

    # A step was finished
    if kind == 'step_done':
        step = data['next']
        praise = random.choice(["Done.", "Nice work.", "Great job."])
        return (f"{praise} Rest {data['rest']} seconds. "
                f"Up next: {step.reps} {display_name(step.exercise).lower()}.")

    # The rest is over
    if kind == 'rest_over':
        name = display_name(data['step'].exercise).lower()
        return random.choice([f"Rest's over. {name.capitalize()}, go.", f"Back to it. {name.capitalize()}."])

    # The user has not started yet
    if kind == 'idle':
        return f"Whenever you're ready, start your {display_name(data['step'].exercise).lower()}."

    # The session ended
    if kind == 'finished':
        summary = data['summary']
        if summary['planned']:
            done = (f"{summary['complete']} of {len(summary['rows'])} exercises complete.")
            if summary['complete'] == 0:
                return f"Workout ended. {done}"
            return f"Workout done. {done} Great work."
        return f"Session done. {summary['total_reps']} reps in total. Nice work."
    return None


# Define function to build the download address of a Piper voice
def voice_url(voice, extension):
    """
    Address of a voice file in the rhasspy/piper-voices repository

    Parameters:
        voice (string voice name, e.g. 'en_US-lessac-medium')
        extension (string '.onnx' or '.onnx.json')

    Returns:
        URL string
    """

    # Names look like <language>-<speaker>-<quality>, stored under en/en_US/<speaker>/<quality>/
    language, speaker, quality = voice.split('-')
    return ('https://huggingface.co/rhasspy/piper-voices/resolve/main/'
            f'{language[:2]}/{language}/{speaker}/{quality}/{voice}{extension}')


class VoiceWorker(QThread):
    """
    Background thread that turns lines into speech with a Piper neural voice
    and keeps every line as a WAV file, so repeated lines play instantly
    """

    # Signals: a line is ready to play (text, WAV path, rep number?), status text
    ready = Signal(str, str, bool)
    status = Signal(str)

    # Define function to set up the worker
    def __init__(self, voice=DEFAULT_VOICE, parent=None):
        """
        Create the worker with an empty request queue

        Parameters:
            voice (string Piper voice name)
            parent (QObject or None)

        Returns:
            none
        """

        # Set up the thread; loaded turns True once the voice works
        super().__init__(parent)
        self.voice_name = voice
        self.requests = queue.Queue()
        self.loaded = False

    # Define function to ask for a line
    def request(self, text, is_count):
        """
        Queue a line to be spoken

        Parameters:
            text (string line)
            is_count (bool True for rep numbers)

        Returns:
            none
        """

        # The thread picks it up in order
        self.requests.put((text, is_count))

    # Define function to stop the worker
    def stop(self):
        """
        Ask the worker loop to end

        Parameters:
            none

        Returns:
            none
        """

        # An empty item wakes the loop and ends it
        self.requests.put(None)

    # Define function to find the WAV file for a line
    def wav_path(self, text):
        """
        File name for a line, based on the voice and the exact text

        Parameters:
            text (string line)

        Returns:
            path string in CACHE_DIR
        """

        # Same voice and text always give the same file
        key = hashlib.sha1(f'{self.voice_name}|{SPEED}|{text}'.encode()).hexdigest()[:16]
        return os.path.join(CACHE_DIR, f'{key}.wav')

    # Define function to make the WAV file for a line if it does not exist
    def render(self, voice, config, text):
        """
        Synthesize a line to its WAV file (skipped if it is already cached)

        Parameters:
            voice (PiperVoice)
            config (SynthesisConfig)
            text (string line)

        Returns:
            path string of the WAV file
        """

        # Reuse the file if this line was spoken before
        path = self.wav_path(text)
        if not os.path.exists(path):
            with wave.open(path + '.part', 'wb') as wav_file:
                voice.synthesize_wav(text, wav_file, syn_config=config)
            os.replace(path + '.part', path)
        return path

    # Define function to load the Piper voice, downloading it the first time
    def load_voice(self):
        """
        Load the Piper voice model

        Parameters:
            none

        Returns:
            PiperVoice, SynthesisConfig
        """

        # The package was renamed from piper to piper_tts in newer versions
        try:
            from piper_tts import PiperVoice, SynthesisConfig
        except ImportError:
            from piper import PiperVoice, SynthesisConfig

        # Download the voice model and its settings once
        os.makedirs(CACHE_DIR, exist_ok=True)
        model_path = os.path.join(MODELS_DIR, f'{self.voice_name}.onnx')
        for extension in ('.onnx', '.onnx.json'):
            path = model_path.replace('.onnx', extension)
            if not os.path.exists(path):
                self.status.emit(f'Downloading coach voice {self.voice_name}...')
                urllib.request.urlretrieve(voice_url(self.voice_name, extension), path + '.part')
                os.replace(path + '.part', path)

        # Load it with the coach's speaking speed
        return PiperVoice.load(model_path), SynthesisConfig(length_scale=SPEED)

    # Define function to run the worker loop
    def run(self):
        """
        Load the voice, make the rep numbers ahead of time, then speak lines on request

        Parameters:
            none

        Returns:
            none
        """

        # Without Piper the coach falls back to the built-in Windows voice
        try:
            voice, config = self.load_voice()
            self.loaded = True
            self.status.emit(f'Coach voice: {self.voice_name}')
        except Exception as error:
            self.status.emit(f'Coach voice: built-in (Piper unavailable: {error})')
            return

        # Make the rep numbers now so counting never waits
        for number in range(1, PREMADE_COUNTS + 1):
            if not self.requests.empty():
                break
            self.render(voice, config, str(number))

        # Speak each requested line; skip old rep numbers if newer lines are waiting
        while True:
            item = self.requests.get()
            if item is None:
                break
            text, is_count = item
            if is_count and not self.requests.empty():
                continue
            try:
                self.ready.emit(text, self.render(voice, config, text), is_count)
            except Exception as error:
                self.status.emit(f'Coach voice error: {error}')


class Coach(QObject):
    """
    Speaks session events out loud and shows them as a caption
    """

    # Signals: every line (for the on-screen caption), and voice status text
    said = Signal(str)
    status = Signal(str)

    # Define function to set up the coach voice
    def __init__(self, voice=DEFAULT_VOICE, parent=None):
        """
        Start the Piper voice worker, with Qt text-to-speech as the fallback

        Parameters:
            voice (string Piper voice name)
            parent (QObject or None)

        Returns:
            none
        """

        # Set up the object and start unmuted
        super().__init__(parent)
        self.muted = False

        # Audio player for the Piper lines
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
            self.player = QMediaPlayer(self)
            self.audio = QAudioOutput(self)
            self.player.setAudioOutput(self.audio)
            self.playing_state = QMediaPlayer.PlaybackState.PlayingState
        except Exception:
            self.player = None

        # Piper voice in the background (only useful if audio can be played)
        self.worker = VoiceWorker(voice, self)
        self.worker.ready.connect(self.play)
        self.worker.status.connect(self.status)
        self.worker.status.connect(print)
        if self.player:
            self.worker.start()

        # Built-in voice, used until Piper is ready or if it fails
        try:
            from PySide6.QtTextToSpeech import QTextToSpeech
            self.speech = QTextToSpeech(self)
            self.speaking_state = QTextToSpeech.State.Speaking
        except Exception:
            self.speech = None

    # Define function to react to a list of session events
    def handle(self, events):
        """
        Say the line for each event

        Parameters:
            events (list of event tuples from Session)

        Returns:
            none
        """

        # Turn each event into a line and say it
        for kind, data in events:
            line = line_for(kind, data)
            if line:
                self.say(line, is_count=(kind == 'rep'))

    # Define function to check whether the coach is talking
    def busy(self):
        """
        Check whether either voice is speaking right now

        Parameters:
            none

        Returns:
            True while a line is playing
        """

        # Piper audio playing, or the built-in voice speaking
        playing = self.player is not None and self.player.playbackState() == self.playing_state
        speaking = self.speech is not None and self.speech.state() == self.speaking_state
        return playing or speaking

    # Define function to say one line
    def say(self, line, is_count=False):
        """
        Show a line as a caption and speak it unless muted

        Parameters:
            line (string text to say)
            is_count (bool True for rep numbers, which are skipped when busy)

        Returns:
            none
        """

        # Always update the caption
        self.said.emit(line)

        # Stay quiet when muted, and skip a rep number rather than queue it
        if self.muted or (is_count and self.busy()):
            return

        # Piper when it is ready, otherwise the built-in voice
        if self.worker.loaded:
            self.worker.request(line, is_count)
        elif self.speech is not None:
            if self.busy():
                self.speech.stop()
            self.speech.say(line)

    # Define function to play a line the Piper worker has made
    def play(self, text, path, is_count):
        """
        Play a finished WAV line, cutting off anything older

        Parameters:
            text (string line, unused)
            path (string WAV file)
            is_count (bool True for rep numbers)

        Returns:
            none
        """

        # Respect mute, and never cut off a sentence for a rep number
        if self.muted or (is_count and self.busy()):
            return

        # Stop whatever is playing and play the new line
        self.player.stop()
        self.player.setSource(QUrl.fromLocalFile(path))
        self.player.play()

    # Define function to stop the voice worker
    def stop(self):
        """
        Stop the background voice thread before the app closes

        Parameters:
            none

        Returns:
            none
        """

        # End the worker loop and wait for it
        self.worker.stop()
        self.worker.wait(2000)
