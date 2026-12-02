"""
Experiment utilities for LSTM-baseline experiments.
"""
import time
import numpy as np
import pandas as pd
import tensorflow as tf

from .config import ExperimentConfig
from tensorflow.keras.optimizers import Adam, SGD
from sklearn.metrics import f1_score
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping
from tensorflow.keras.layers import TimeDistributed, Dense, Dropout

from .visualization import print_report, plot_training_history

SEED = 42

def _set_random_seed(seed):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)

def _create_optimizer(config):
    if config.compile_config.optimizer.fn == Adam:
        return Adam(learning_rate=config.compile_config.optimizer.learning_rate)
    elif config.compile_config.optimizer.fn == SGD:
        return SGD(learning_rate=config.compile_config.optimizer.learning_rate)
    else:
        raise ValueError(f"Unsupported optimizer: {config.compile_config.optimizer}")

def _create_layer(layer, layer_count, return_sequences=True):
    return layer.fn(layer.units,
                    name=layer.gen_layer_name(layer_count),
                    return_sequences=return_sequences)

def create_model(config: ExperimentConfig, verbose=0):
    # create model: recurrent layer -> dropout -> softmax output
    model = tf.keras.Sequential(name=config.name)
    model.add(tf.keras.Input(shape=config.input_layer.shape))

    # add backbone ResNet50v2
    #model.add(ResNet50V2(name=f'{params['prefix']}_ResNet50V2'))
    resnet = ResNet50V2(
        weights=config.cnn_layer.weights,
        include_top=config.cnn_layer.include_top,
        pooling=config.cnn_layer.pooling,
        input_shape=config.cnn_layer.input_shape
    )
    resnet.trainable = config.cnn_layer.trainable
    if config.cnn_layer.time_distributed:
        model.add(TimeDistributed(resnet, name=f'{config.prefix}_timedistributed'))
    else:
        model.add(resnet)

    # for multiple recurrent layers
    hidden_layers = config.rnn_layers
    layer_count = None
    if len(hidden_layers) > 1:
        layer_count = 1
        for layer in hidden_layers[:-1]:
            model.add(_create_layer(layer, layer_count,
                                    return_sequences=True))
            layer_count += 1
    layer = hidden_layers[-1]
    model.add(_create_layer(layer, layer_count, return_sequences=False))
    
    # model.add(Dropout(config.dropout_rate, name=f'{config.prefix}_dropout'))
    model.add(Dropout(config.dropout, name=f'{config.prefix}_dropout'))
    model.add(Dense(config.output_layer.units,
                    activation=config.output_layer.activation,
                    name='output'))
    
    # compile model
    optimizer = _create_optimizer(config)
    model.compile(
        optimizer=optimizer,
        loss = config.compile_config.loss,
        metrics = config.compile_config.metrics
    )

    if verbose > 0:
        model.summary()

    return model

def _train_model(model, config: ExperimentConfig, verbose=0):
    # early-stopping moniters the validation loss
    early_stopping = EarlyStopping(monitor=config.early_stopping_config.monitor,
                                   patience=config.early_stopping_config.patience,
                                   restore_best_weights=config.early_stopping_config.restore_best_weights)

    callbacks = [early_stopping]
    if config.store_history:
        csv_logger = CSVLogger(config.store_history, append=True)
        callbacks.append(csv_logger)

    history = model.fit(config.training_dataset,
                        validation_data=(config.validation_dataset),
                        epochs = config.epoch,
                        batch_size = config.batch_size,
                        callbacks = callbacks,
                        verbose = verbose)
    return history

def run_experiment(config: ExperimentConfig, verbose=0):
    '''
    Run an experiment with the given configuration.

    Args:
        config: An instance of ExperimentConfig containing the experiment settings.
        verbose: Verbosity level (default is 0).
    '''
    if verbose == 0:
        # print experiment name only
        print(f"{config.name} ...", end=" ")

    start = time.time()

    _set_random_seed(SEED)

    # create the model based on the configuration
    model = create_model(config, verbose=verbose)

    # train the model
    history = _train_model(model, config, verbose=verbose)

    # evaluate with testing data
    test_loss, test_accuracy = model.evaluate(config.test_dataset, verbose=verbose)
    
    # calculation for the report
    val_loss, val_accuracy   = model.evaluate(config.validation_dataset, verbose=verbose)
    y_val_pred = np.argmax(model.predict(config.validation_dataset, verbose=verbose), axis=1)

    y_val = []
    for _, label in iter(config.validation_dataset):
        y_val.extend(label.numpy().flatten().tolist())
    val_f1 = f1_score(y_val, y_val_pred, average=config.f1_average)
    
    report = {
        'Val accuracy': val_accuracy,
        'Val macro F1': val_f1,
        'Test Accuracy': test_accuracy,
        'Test Loss': test_loss,
        'Epochs run': len(history.history['loss']),
        'Parameters': str(config),
    }
    
    if verbose == 0:
        print(f'({time.time() - start:.2f}s)', end=" ... ")
        # print_report(pd.DataFrame([report]), params['Experiment Name'])
    else:
        print_report(pd.DataFrame([report]))
        plot_training_history(history.history)

    del history
   
    return (model, report)