"""
Here defines the baseline experiment configuration.

Every experiment should have a copy of this baseline configuration and then
adjust it according to the specific needs of the experiment.
"""

import datetime

from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.layers import LSTM
from tensorflow.keras.optimizers import Adam

from .config import ExperimentConfig

# Locations of the shared data (relative to this notebook)
DATA_ROOT    = '../../DATA/orig_data/ucf101/'

# Split names used in the feature file names and as dictionary keys
TRAIN      = 'train'
VALIDATION = 'val'
TEST       = 'test'

SELECTED_CLASSES = ['BodyWeightSquats', 'Lunges', 'PushUps', 'WallPushups',
                    'PullUps', 'HandstandPushups', 'JumpingJack', 'JumpRope']

def _classes_to_dict(classes):
    return {cls: idx for idx, cls in enumerate(classes)}

CLASS_MAP = _classes_to_dict(SELECTED_CLASSES)

def build_config(prefix='baseline'):
    input_shape=(16, 224, 224, 3)
    cfg = ExperimentConfig(name='Baseline',
                                prefix=prefix,
                                ignore_atts=['setting', 'training_dataset',
                                             'validation_dataset', 'test_dataset'])
    cfg.setting = '-'

    cfg.epoch = 300
    cfg.batch_size = 8

    cfg.set_input_layer(input_shape)
    cfg.set_cnn_layer(ResNet50V2,
                        weights='imagenet',
                        include_top=False,
                        pooling='avg',
                        input_shape=input_shape[1:],
                        trainable=False,    # Freeze the CNN in the baseline configuration
                        time_distributed=True)
    cfg.add_rnn_layer(LSTM, 256)
    cfg.dropout = 0.5
    cfg.set_output_layer(len(SELECTED_CLASSES), 'softmax')

    cfg.set_compile_config(Adam, 0.001,
                            'sparse_categorical_crossentropy',
                            ['accuracy'])
    cfg.set_early_stopping_config(monitor='val_loss',
                                    patience=50,
                                    restore_best_weights=True)

    cfg.f1_average = 'macro'

    #output_name = f'{base_cfg.prefix}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
    
    return cfg

BASE_CONFIG = build_config()