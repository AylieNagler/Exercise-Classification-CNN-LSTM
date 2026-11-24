"""
Frame buffer for passing frames between threads.

This module defines a class for storing and retrieving frames in a thread-safe manner.
It is used for communication between the camera capture thread, the ResNet-50 processing thread,
and the main window update thread.
"""

import numpy as np
import cv2
import queue
import threading

class Frame(object):
    def __init__(self, frame, sequence_number, timestamp):
        self._data = frame
        self._sequence_number = sequence_number
        self._timestamp = timestamp
        
    @property
    def data(self):
        return self._data

    @property
    def sequence_number(self):
        return self._sequence_number

    @property
    def timestamp(self):
        return self._timestamp
        
class Clip:
    def __init__(self, frames: np.ndarray, last_seq: int, last_timestamp: float):
        self._frames = frames
        self._last_seq = last_seq
        self._timestamp = last_timestamp

    @property
    def frames(self):
        return self._frames

    @property
    def seq_id(self):
        return self._last_seq

    @property
    def timestamp(self):
        return self._timestamp
        
class FrameBuffer(threading.Thread):
    def __init__(self, subscriber=None, buffer_size=32, read_step=4, clip_size=16):
        super().__init__()
        # buffer size means how many frames we can store before overwriting old ones
        self._buffer_size = buffer_size
        # buffer length means how many elements in the frame arrays (twice the buffer size)
        self._buffer_length = buffer_size * 2
        self._read_step = read_step
        self._clip_size = clip_size
        
        self._subscriber = subscriber
        
        self._stop_event = threading.Event()
        self._queue = queue.Queue()
        
        self._initial_buffer()
        
    def _initial_buffer(self):
        
        # actual buffer arrays will have length equal to buffer_length
        self._frames = np.empty((self._buffer_length, 224, 224, 3), dtype=np.uint8)
        self._sequence_numbers = np.empty((self._buffer_length,), dtype=np.int64)
        self._timestamps = np.empty((self._buffer_length,))
        
        self._write_index = 0
        self._buff_count = 0
        self._last_sent = -1

    def _process_frame(self, frame: Frame):
        frame_data = frame.data

        if frame_data.shape != (224, 224, 3):
            frame_data = cv2.resize(frame_data, (224, 224))

        # Write into both halves of the circular buffer.
        index = self._write_index
        copy_index = index + self._buffer_size

        for i in (index, copy_index):
            self._frames[i] = frame_data
            self._sequence_numbers[i] = frame.sequence_number
            self._timestamps[i] = frame.timestamp

        # Update the write index for every frame.
        self._write_index = (
            index + 1
        ) % self._buffer_size

        self._buff_count += 1

        # Wait until a complete clip is available.
        if self._buff_count < self._clip_size:
            return

        if self._subscriber is None:
            return

        if self._buff_count - self._last_sent < self._read_step:
            return

        clip_end = copy_index + 1
        clip_start = clip_end - self._clip_size

        clip = Clip(
            frames=self._frames[clip_start:clip_end].copy(),
            last_seq=self._sequence_numbers[clip_end - 1],
            last_timestamp=self._timestamps[clip_end - 1]
        )

        try:
            self._subscriber.put_nowait(clip)
        except queue.Full:
            pass

        self._last_sent = self._buff_count

        
    def stop(self):
        self._stop_event.set()
        self._queue.put_nowait(None)
        
    def run(self):
        while not self._stop_event.is_set():
            try:
                frame = self._queue.get()
                if frame is None:
                    self._initial_buffer()
                    continue
                
                self._process_frame(frame)
            except queue.Empty:
                continue
            
    @property
    def q(self):
        return self._queue