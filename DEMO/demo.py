"""
Demonstration of the final project functionality.

In this demonstration, we will showcase the integration of the camera feed with
the message panel and recognition of a user's actions in real-time.

The demo will run three (maybe four if necessary) threads concurrently:
- one for capturing the camera feed and then dispatching frames to the
  subscribers.
- one for main window updates. main window subscribes frames from capturing
  thread and messages from the trained model thread.
- one for ResNet-50, which subscribes frames from the capturing thread and then
  dispatches the processed frames to the trained model thread. (In the first
  implementation, it will work with a LSTM layer to predict actions)
- one for recognizing user actions in real-time by the trained model. (It might
  be implemented in the next stage if needed)

Four queues will be used for communication between these threads:
- Q1 for passing frames from the camera capture thread to the main window
  update thread
- Q2 for passing frames to the ResNet-50 processing thread
- Q3 for passing processed frames from the ResNet-50 thread to the trained
  model thread
- Q4 for passing recognized actions to the main window update thread

Therefore, the main window thread will hold two queues:
- one for receiving frames from the camera capture thread
- one for receiving messages, currently especially recognized actions from the
  trained model thread.
  
From implementation perspective:
- Q1 and Q2 are two entities of the same class, both used for passing frames
  between threads.
- Q3 can be a same class as Q1 and Q2, but transferring a groupd of processed
  frames (16 frames) instead of single frames.
- Q4 transfers messages, especially recognized actions

"""
import numpy as np
import datetime
import queue
import sys

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QHBoxLayout, QVBoxLayout, QLabel,
    QPushButton, QProgressBar, QListWidget,
    QSlider, QSplitter, QComboBox, QFileDialog
)
from PySide6.QtGui import QImage
from PySide6.QtCore import Qt, QThread, Signal, Slot, QUrl
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtMultimedia import (
    QCamera, QMediaCaptureSession, QMediaDevices, QMediaPlayer, QVideoFrame
)
from predict import Frame, Message, Predictor

class MessageSubscriber(QThread):
    message_received = Signal(object)
    _STOP = object()
    
    def __init__(self, msg_queue: queue.Queue, parent=None):
        super().__init__(parent)
        self._msg_queue = msg_queue
    
    def run(self):
        while True:
            try:
                message = self._msg_queue.get()
                if message is self._STOP:
                    break
                self.message_received.emit(message)
            except queue.Empty:
                continue
              
    def stop(self):
        self._msg_queue.put(self._STOP)

class MainWindow(QMainWindow):
    def __init__(self, msg_queue, predict_thd, step=1):
        super().__init__()
        
        self._debug = False
        # self._saved_frames = 0
        
        self._frame_count = 0
        self._confidence_threshold = 0.85
        self._msg_queue = msg_queue
        
        self._msg_subscriber = MessageSubscriber(self._msg_queue, self)
        self._msg_subscriber.message_received.connect(self.on_message_received)
        self._msg_subscriber.start()
        
        self._predict_thd = predict_thd
        #self._frame_step = 6
        # Sequentially process every frame
        self._frame_step = step
        if predict_thd:
            self._subscriber = predict_thd.frame_queue

        self._setup_layout()
        
    def closeEvent(self, event):
        self._camera.stop()
        self._msg_subscriber.stop()
        self._predict_thd.stop()
        self._msg_subscriber.wait()
        self._predict_thd.join()
        event.accept()

    def _setup_layout(self):
        self.setWindowTitle("Final Project Demo")
        self.setGeometry(100, 100, 1200, 800)

        splitter = QSplitter(Qt.Horizontal)
        
        # left: video player
        left = QWidget()
        left_layout = QVBoxLayout(left)
        
        self._video_widget = QVideoWidget()
        self._video_widget.setStyleSheet("background-color: #20242B;")
        self._video_widget.setAspectRatioMode(Qt.KeepAspectRatio)

        self._player = QMediaPlayer()
        self._player.setVideoOutput(self._video_widget)
        
        self._source_selector = QComboBox()
        self._source_selector.addItems(
          ['Live Camera', 'Video File']
        )
        # default to Live Camera
        self._source_selector.setCurrentIndex(0)
        # TOOD：initialize camera if Live Camera is selected
        devices = QMediaDevices.videoInputs()
        self._camera = QCamera(
            devices[0] if devices else QMediaDevices.defaultVideoInput()
        )
        #for device in devices:
        for fmt in devices[0].videoFormats():
            resolution = fmt.resolution()
            if resolution.width() >= 1280:
                print("Found suitable resolution:", resolution)
                self._camera.setCameraFormat(fmt)
                break
        self._capture_session = QMediaCaptureSession(self)
        self._capture_session.setCamera(self._camera)
        self._capture_session.setVideoOutput(self._video_widget)
        # subscribe to frames dispatch
        self._video_widget.videoSink().videoFrameChanged.connect(
            self.on_video_frame
        )
        self._camera.start()
        
        self._source_button = QPushButton("Open File")
        self._source_button.setVisible(False)
        self._progress_slider = QSlider(Qt.Horizontal)
        
        self._source_selector.currentIndexChanged.connect(
            self.on_source_changed
        )
        self._source_button.clicked.connect(
            self.open_source
        )
        
        self._source_layout = QHBoxLayout()
        self._source_layout.addWidget(self._source_selector)
        self._source_layout.addWidget(self._source_button)
        
        left_layout.addLayout(self._source_layout)
        left_layout.addWidget(self._video_widget, 1)
        left_layout.addWidget(self._progress_slider)

        # right: message panel
        right = QWidget()
        right_layout = QVBoxLayout(right)
        
        title = QLabel("Recognition Results")
        title.setStyleSheet("font-weight: bold; font-size: 16px;")
        
        self._action_label = QLabel("Waitting...")
        self._action_label.setStyleSheet("font-size: 28px; font-weight: bold;")
        
        self._confidence_bar = QProgressBar()
        self._confidence_bar.setRange(0, 100)
        self._confidence_bar.setValue(0)

        self._latency_label = QLabel("Processing delay: -- ms")
        
        history_title = QLabel("Recent Predictions")
        self._history_list = QListWidget()
        
        right_layout.addWidget(title)
        right_layout.addWidget(self._action_label)
        right_layout.addWidget(QLabel("Confidence"))
        right_layout.addWidget(self._confidence_bar)
        right_layout.addWidget(self._latency_label)
        right_layout.addSpacing(10)
        right_layout.addWidget(history_title)
        right_layout.addWidget(self._history_list, 1)
        
        self._threshold_label = QLabel(f"Confidence Threshold: {self._confidence_threshold*100:.0f}%")
        self._threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self._threshold_slider.setRange(0, 100)
        self._threshold_slider.setValue(int(self._confidence_threshold * 100))
        self._threshold_slider.valueChanged.connect(self.on_threshold_changed)
        right_layout.addWidget(self._threshold_label)
        right_layout.addWidget(self._threshold_slider)
        
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([600, 400])
        
        self.setCentralWidget(splitter)

    def update_prediction(self, action: str, confidence: float, timestamp):
        action_label = action
        if confidence < self._confidence_threshold:
            action_label = "Unrecognized"
        
        self._action_label.setText(action_label)
        self._confidence_bar.setValue(int(confidence * 100))
        
        now = datetime.datetime.now().timestamp()
        self._latency_label.setText(f"Processing delay: {(now - timestamp)*1000:.0f} ms")
        
        # history record the prediction result rather than the action label
        self._history_list.insertItem(0, f"{action} ({confidence*100:.2f}%) - {timestamp}")
        
    def on_source_changed(self, index: int):
        if index == 0:
            self._player.stop()
            self._source_button.setDisabled(True)
            self._source_button.setVisible(False)
            self._capture_session.setVideoOutput(self._video_widget)
            self._camera.start()
        elif index == 1:
            self._camera.stop()
            self._player.setVideoOutput(self._video_widget)
            self._source_button.setDisabled(False)
            self._source_button.setVisible(True)

    def open_source(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Video File", "", "Video Files (*.mp4 *.avi *.mov)")
        if path:
            self._player.setSource(QUrl.fromLocalFile(path))
            self._player.play()
        
    def on_threshold_changed(self, value: int):
        self._confidence_threshold = value / 100.0
        self._threshold_label.setText(f"Confidence Threshold: {self._confidence_threshold*100:.0f}%")
        
    def _frame_to_numpy(self, frame: QImage) -> np.ndarray:
        image = frame.convertToFormat(
            QImage.Format.Format_RGB888
        )

        if image.isNull():
            raise ValueError("Invalid video frame")

        data = np.frombuffer(
            image.constBits(),
            dtype=np.uint8
        )
        #return data

        height = image.height()
        width = image.width()
        stride = image.bytesPerLine()
        
        data = data.reshape(height, stride)
        data = data[:, :width * 3]
        # print("Reshaped data to:", data.shape)

        return data.reshape(height, width, 3)
        
    @Slot(QVideoFrame)
    def on_video_frame(self, frame: QVideoFrame):
        # Process the video frame here
        # send the frame to the frame buffer or processing pipeline
        if not frame.isValid():
            return
        
        self._frame_count += 1
        if self._frame_count % self._frame_step > 0:
            return
        
        if self._debug:
            print(f"Frame resolution: {frame.width()}x{frame.height()}")
            
        image = frame.toImage()
        if image.isNull():
            return
        
        # if self._saved_frames < 16:
        #     filename = f"./test/frame_{self._saved_frames:02d}.png"
        #     print(f"Saving frame to {filename}")
        #     image.save(filename)
        #     self._saved_frames += 1
        
        if self._debug:
            print(f"Image resolution: {image.width()}x{image.height()}")
            
        # Convert QImage to numpy array
        image = self._frame_to_numpy(image)
        if self._debug:
            print("NumPy dtype:", getattr(image, "dtype", None))
            print("Shape:", getattr(image, "shape", None))
            self._debug = False
            
        try:
            self._subscriber.put_nowait(Frame(image, self._frame_count, datetime.datetime.now().timestamp()))
        except:
            print(f"queue is full ({self._subscriber.qsize()})")
        
    @Slot(object)
    def on_message_received(self, message: Message):
        self.update_prediction(
            message.class_info.class_name,
            message.confidence,
            message.timestamp
        )

def load_model(model_file):
    import tensorflow as tf

    model = tf.keras.models.load_model(
        model_file,
        compile=False
    )

    # Warm-up inference
    dummy_input = np.zeros(
        (1, 16, 224, 224, 3),
        dtype=np.float32
    )

    model(dummy_input, training=False).numpy()

    return model

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # model_file = 'baseline_20261122_pretrained.keras'
    model_file = 'baseline2_1795930152.keras'
    # Initialize the frame buffer and prediction threads
    msg_queue = queue.Queue()
    selected_classes = ['BodyWeightSquats', 'Lunges', 'PushUps', 'WallPushups',
                        'PullUps', 'HandstandPushups', 'JumpingJack', 'JumpRope']
    
    model = load_model(model_file)
    predict_thd = Predictor(model, classes=selected_classes, subscriber=msg_queue)
    predict_thd.start()
    
    window = MainWindow(msg_queue, predict_thd)
    window.show()

    sys.exit(app.exec())