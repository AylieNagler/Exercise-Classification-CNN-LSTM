"""
Prediction module use the trained model to make predictions on input data.

After predicting, it will push the results to the subscriber queue.
"""

import queue
import threading
import numpy as np

from frame_buffer import Clip

class ClassInfo:
    def __init__(self, class_id, class_name):
        self._class_id = class_id
        self._class_name = class_name

    @property
    def class_id(self):
        return self._class_id

    @property
    def class_name(self):
        return self._class_name
    
class Message:
    def __init__(self, class_info, confidence, timestamp):
        self._class_info = class_info
        self._confidence = confidence
        self._timestamp = timestamp
        
    @property
    def class_info(self):
        return self._class_info

    @property
    def confidence(self):
        return self._confidence

    @property
    def timestamp(self):
        return self._timestamp

class Predictor(threading.Thread):
    def __init__(self, model, classes, subscriber=None):
        super().__init__()
        self._stop_event = threading.Event()
        self._model = model
        self._classes = classes
        self._class_dict = {}
        for i in range(len(classes)):
            self._class_dict[classes[i]] = i

        self._subscriber = subscriber
        self._last_pred_seq_id = -1
        
        self._queue = queue.Queue()

    def stop(self):
        self._queue.put_nowait(None)
        self._stop_event.set()

    def put_nowait(self, clip: Clip):
        self._queue.put_nowait(clip)

    def run(self):
        while not self._stop_event.is_set():
            try:
                clip = self._queue.get()
                
                if clip is None:
                    break

                if clip.seq_id - self._last_pred_seq_id < 30:
                    continue
                
                clip_data = np.expand_dims(clip.frames, axis=0)
                #predictions = self._model.predict(clip_data, verbose=0)
                # print("Predictions:", predictions)
                clip_data = clip_data.astype(np.float32)

                predictions = self._model(
                    clip_data,
                    training=False
                ).numpy()

                class_id = int(np.argmax(predictions))
                # print("Class ID:", class_id)
                confidence = float(predictions[0][class_id])
                
                if confidence < 0.5:
                    continue
                
                if self._subscriber:
                    try:
                        class_name = self._classes[class_id]
                    except IndexError:
                        class_name = str(class_id)
                    class_info = ClassInfo(class_id, class_name)
                    message = Message(class_info, confidence, clip.timestamp)
                    self._subscriber.put_nowait(message)
                self._last_pred_seq_id = clip.seq_id
                
            except queue.Empty:
                continue
            
       
    @property
    def frame_queue(self):
        return self._queue