"""
Prediction module use the trained model to make predictions on input data.

After predicting, it will push the results to the subscriber queue.
"""
import cv2
import datetime
import queue
import threading
import numpy as np
from tensorflow.keras.applications.imagenet_utils import preprocess_input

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
    
def predict_clip(model, clip, timestamp, classes, msg_que):
    # start = datetime.datetime.now().timestamp()
    # print(f"===> Clip shape: {clip.shape}")
    data = np.expand_dims(clip, axis=0)
    data = preprocess_input(data)
    
    # predictions = model(data, training=False)
    predictions = model.predict(data, verbose=0)
    # print("Predictions: ", predictions)
    class_id = int(np.argmax(predictions))
    # print("Class ID: ", class_id)
    confidence = float(predictions[0][class_id])
    # print(f"Prediction time: {datetime.datetime.now().timestamp() - start:.4f} s")

    if confidence < 0.5:
        # ignore
        return

    try:
        class_name = classes[class_id]
    except IndexError:
        class_name = str(class_id)
    class_info = ClassInfo(class_id, class_name)
    message = Message(class_info, confidence, timestamp)
    msg_que.put_nowait(message)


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
        
        self._frames = []
        self._buff_count = 0
        self._batch_size = 16
        self._buffer_length = self._batch_size * 2
        self._initial_buffer()
        self._queue = queue.Queue(maxsize=4)
        
        self._predict_thread = None

    def stop(self):
        self._queue.put_nowait(None)
        self._stop_event.set()
        
    def _initial_buffer(self):
        # actual buffer arrays will have length equal to buffer_length
        self._frames = np.empty((self._buffer_length, 224, 224, 3), dtype=np.uint8)
        self._write_index = 0

    def _process_frame(self, frame: Frame):
        frame_data = frame.data

        if frame_data.shape != (224, 224, 3):
            frame_data = cv2.resize(frame_data, (224, 224))

        # Write into both halves of the circular buffer.
        index = self._write_index
        copy_index = index + self._batch_size

        for i in (index, copy_index):
            self._frames[i] = frame_data

        # Update the write index for every frame.
        self._write_index = (
            index + 1
        ) % self._batch_size

        self._buff_count += 1

        # Wait until a complete clip is available.
        if self._buff_count < self._batch_size:
            return

        if self._subscriber is None:
            return
        
        if self._predict_thread and self._predict_thread.is_alive():
            return

        clip_end = copy_index + 1
        clip_start = clip_end - self._batch_size
        clip = self._frames[clip_start:clip_end].copy()
        # clip = Clip(
        #     frames=self._frames[clip_start:clip_end].copy(),
        #     last_seq=self._sequence_numbers[clip_end - 1],
        #     last_timestamp=self._timestamps[clip_end - 1]
        # )
        self._predict_clip(clip, frame.timestamp)


    def _predict_clip(self, clip, timestamp):
        model = self._model
        classes = self._classes
        subscriber = self._subscriber
        buff_count = self._buff_count
        self._predict_thread = threading.Thread(
            target=predict_clip,
            args=(model, clip, timestamp, classes, subscriber),
            name=f"Predicting - {buff_count}"
        )
        self._predict_thread.start()
        
        #self._count_temp_thread()
        
    def _count_temp_thread(self):
        for thread in threading.enumerate():
            print(
                thread.name,
                thread.ident,
                thread.is_alive()
            )
    
    def run(self):
        while not self._stop_event.is_set():
            try:
                frame = self._queue.get()
                # print("Got a frame: ", frame)
                if frame is None:
                    break
                
                self._process_frame(frame)
                
            except queue.Empty:
                continue
            
       
    @property
    def frame_queue(self):
        return self._queue