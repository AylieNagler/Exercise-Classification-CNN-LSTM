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

def _build_baseline_config(prefix='baseline'):
    input_shape=(16, 224, 224, 3)
    base_cfg = ExperimentConfig(name='Baseline',
                                prefix=prefix,
                                ignore_atts=['setting', 'training_dataset',
                                             'validation_dataset', 'test_dataset'])
    base_cfg.setting = '-'

    base_cfg.epoch = 300
    base_cfg.batch_size = 8

    base_cfg.set_input_layer(input_shape)
    base_cfg.set_cnn_layer(ResNet50V2,
                        weights='imagenet',
                        include_top=False,
                        pooling='avg',
                        input_shape=input_shape[1:],
                        trainable=False,    # Freeze the CNN in the baseline configuration
                        time_distributed=True)
    base_cfg.add_rnn_layer(LSTM, 256)
    base_cfg.dropout = 0.5
    base_cfg.set_output_layer(len(SELECTED_CLASSES), 'softmax')

    base_cfg.set_compile_config(Adam, 0.001,
                            'sparse_categorical_crossentropy',
                            ['accuracy'])
    base_cfg.set_early_stopping_config(monitor='val_loss',
                                    patience=50,
                                    restore_best_weights=True)

    base_cfg.f1_average = 'macro'

    #output_name = f'{base_cfg.prefix}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
    
    return base_cfg

BASE_CONFIG = _build_baseline_config()