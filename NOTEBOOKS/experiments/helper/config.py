"""
Configuration classes for neural network experiments.

Structure:
```text
ExperimentConfig
  ├─ optimizer (OptimizerConfig)
  ├─ compile (ModelCompileConfig)
  ├─ early_stopping (EarlyStoppingConfig)
  ├─ input (InputLayerConfig)
  ├─ CNN Layer (CNNLayerConfig)
  ├─ RNN Layers (NNLayerConfig[])
  └─ output (LayerConfig)
```
"""

import time
#import pandas as pd

# from IPython.display import display
from . import dataset


def _filter_parameter_value(k, v):
    '''
    Transforms the parameter values into a string representation when its type
    is not a built-in type. It's used to convert parameter values of experiment
    config.
    '''
    if k == 'Hidden layers':
        layers = []
        for layer in v:
            layers.append(f'{layer["fn"].__name__}({layer["units"]})')
        return layers
    elif k == 'Optimizer':
        return v.__name__
    elif isinstance(v, list):
        return [str(item) for item in v]
    return v

class Config(object):
    def __init__(self, name):
        self._name = name

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, value):
        self._name = value

class OptimizerConfig(object):
    def __init__(self, name=None, fn=None, learning_rate=None):
        self._name = name
        self._fn = fn
        self._learning_rate = learning_rate

    def __str__(self):
        if self._fn is None:
            return f"{self._name.capitalize()}(learning_rate={self._learning_rate})"
        return f"{self._fn.__name__}(learning_rate={self._learning_rate})"
    
    @property
    def name(self):
        return self._name

    @property
    def fn(self):
        return self._fn

    @property
    def learning_rate(self):
        return self._learning_rate

class ModelCompileConfig(object):
    def __init__(self, optimizer, learning_rate=None, loss=None, metrics=None):
        if isinstance(optimizer, str):
            self._optimizer = OptimizerConfig(name=optimizer, learning_rate=learning_rate)
        else:
            self._optimizer = OptimizerConfig(fn=optimizer, learning_rate=learning_rate)
        self._loss = loss
        self._metrics = metrics

    def __str__(self):
        return f"ModelCompileConfig(optimizer={self._optimizer}, loss={self._loss}, metrics={self._metrics})"

    @property
    def optimizer(self):
        return self._optimizer

    @property
    def loss(self):
        return self._loss

    @property
    def metrics(self):
        return self._metrics

class EarlyStoppingConfig(object):
    def __init__(self, monitor='val_loss', patience=10, restore_best_weights=True):
        self._monitor = monitor
        self._patience = patience
        self._restore_best_weights = restore_best_weights

    def __str__(self):
        return f"EarlyStopping(monitor={self._monitor}, patience={self._patience}, restore_best_weights={self._restore_best_weights})"

    @property
    def monitor(self):
        return self._monitor

    @property
    def patience(self):
        return self._patience

    @property
    def restore_best_weights(self):
        return self._restore_best_weights

class LayerConfig(Config):
    def __init__(self, prefix, layer_name):
        super().__init__(f'{prefix}_{layer_name}')

class InputLayerConfig(LayerConfig):
    def __init__(self, shape, prefix):
        super().__init__(prefix, 'input')
        self._shape = shape

    def __str__(self):
        return f"Input(shape={self._shape})"

    @property
    def shape(self):
        return self._shape

class NNLayerConfig(LayerConfig):
    def __init__(self, fn, units, prefix):
        super().__init__(prefix, f"{fn.__name__}")
        self._prefix = prefix
        self._fn = fn
        self._units = units

    def __str__(self):
        return f"{self._fn.__name__}({self._units})"

    @property
    def units(self):
        return self._units

    @units.setter
    def units(self, n: int):
        self._units = n

    @property
    def nn_type(self):
        return self._fn.__name__

    @property
    def fn(self):
        return self._fn

    def gen_layer_name(self, count):
        self._name = f"{self._prefix}_{self._fn.__name__}"
        if count:
            self._name += f"_{count}"
        return self._name

class CNNLayerConfig(LayerConfig):
    def __init__(self, fn, prefix, weights=None, include_top=False, pooling=None, input_shape=None, trainable=False, time_distributed=False):
        super().__init__(prefix, f"{fn.__name__}")
        self._fn = fn
        self._weights = weights
        self._include_top = include_top
        self._pooling = pooling
        self._input_shape = input_shape
        self._trainable = trainable
        self._time_distributed = time_distributed

    def __str__(self):
        return f"{self._fn.__name__}(weights={self._weights}, include_top={self._include_top}, pooling={self._pooling}, input_shape={self._input_shape}, trainable={self._trainable}, time_distributed={self._time_distributed})"

    @property
    def nn_type(self):
        return self._fn.__name__

    @property
    def weights(self):
        return self._weights

    @property
    def include_top(self):
        return self._include_top

    @property
    def pooling(self):
        return self._pooling

    @property
    def input_shape(self):
        return self._input_shape

    @property
    def fn(self):
        return self._fn

    @property
    def time_distributed(self):
        return self._time_distributed

    @property
    def trainable(self):
        return self._trainable

class DenseConfig(Config):
    def __init__(self, name, units, activation):
        super().__init__(name=name)
        self._units = units
        self._activation = activation

    def __str__(self):
        return f"Dense(units={self._units}, activation={self._activation})"

    @property
    def units(self):
        return self._units

    @units.setter
    def units(self, n: int):
        self._units = n

    @property
    def activation(self):
        return self._activation

    @activation.setter
    def activation(self, act: str):
        self._activation = act

class ExperimentConfig(Config):
    def __init__(self, name, prefix=None, ignore_atts=None, store_best_model=True):
        super().__init__(name)
        self._prefix = prefix
        self._input_layer = None
        self._cnn_layer = None
        self._rnn_layers = []
        self._dropout = 0.4
        self._output_layer = None

        self._compile_config = None
        self._early_stopping_config = None

        self._epoch = 10
        self._batch_size = 32
        self._store_best_model = store_best_model
        self._f1_average = 'macro'
        self._store_history = None

        self._training_dataset = None
        self._validation_dataset = None
        self._test_dataset = None

        if ignore_atts:
            self._ignore_atts = ignore_atts
        else:
            self._ignore_atts = []
        if name not in self._ignore_atts:
            self._ignore_atts.append(name)
        if prefix and prefix not in self._ignore_atts:
            self._ignore_atts.append(prefix)

    def __str__(self):
        s = " | ".join(
            f"{k}={_filter_parameter_value(k, v)}"
            for k, v in self.items()
            if not (self._ignore_atts and k in self._ignore_atts)
        )
        return s

    def items_dict(self) -> dict:
        # import inspect
        # props = {}
        # # Inspect type(self) rather than self to avoid triggering getters during discovery
        # for name, attr in inspect.getmembers(type(self), lambda o: isinstance(o, property)):
        #     props[name] = getattr(self, name)
        # return props
        return dict(self.items())


    def items(self) -> list:
        # _dict = self.items_dict()
        # return list(_dict.items())
        return [
            ("Input Layer", self._input_layer),
            ("CNN Layer", self._cnn_layer),
            ("RNN Layers", self._rnn_layers),
            ("Dropout", self._dropout),
            ("Output Layer", self._output_layer),
            ("Compile Config", self._compile_config),
            ("Early Stopping Config", self._early_stopping_config),
            ("Store Best Model", self._store_best_model),
            ("Epoch", self._epoch),
            ("Batch Size", self._batch_size)
        ]


    @property
    def epoch(self):
        return self._epoch

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def input_layer(self):
        return self._input_layer

    @property
    def cnn_layer(self):
        return self._cnn_layer

    @property
    def rnn_layers(self) -> list:
        return self._rnn_layers

    @property
    def output_layer(self):
        return self._output_layer

    @property
    def dropout(self):
        return self._dropout

    @dropout.setter
    def dropout(self, value):
        self._dropout = value

    @property
    def prefix(self):
        return self._prefix

    @property
    def store_best_model(self):
        return self._store_best_model

    @prefix.setter
    def prefix(self, value):
        self._prefix = value

    @epoch.setter
    def epoch(self, value):
        self._epoch = value

    @batch_size.setter
    def batch_size(self, value):
        self._batch_size = value

    @input_layer.setter
    def input_layer(self, layer: InputLayerConfig):
        self._input_layer = layer

    @cnn_layer.setter
    def cnn_layer(self, layer: CNNLayerConfig):
        self._cnn_layer = layer

    @output_layer.setter
    def output_layer(self, layer: DenseConfig):
        self._output_layer = layer

    @property
    def f1_average(self):
        return self._f1_average

    @f1_average.setter
    def f1_average(self, value):
        self._f1_average = value

    @property
    def store_history(self):
        return self._store_history

    @store_history.setter
    def store_history(self, value):
        self._store_history = value

    @property
    def compile_config(self):
        return self._compile_config

    @property
    def early_stopping_config(self):
        return self._early_stopping_config

    @property
    def training_dataset(self):
        return self._training_dataset

    @property
    def validation_dataset(self):
        return self._validation_dataset

    @property
    def test_dataset(self):
        return self._test_dataset

    def set_dataset(self, root_path, data_type, scope, loading_mode=None):
        if data_type == 'train':
            self._training_dataset = dataset.create_tf_dataset(root_path,
                                                               data_type,
                                                               sample_classes=scope,
                                                               batch_size=self._batch_size,
                                                               loading_mode=loading_mode)
        elif data_type == 'val':
            self._validation_dataset = dataset.create_tf_dataset(root_path,
                                                                 data_type,
                                                                 sample_classes=scope,
                                                                 batch_size=self._batch_size,
                                                                 loading_mode=loading_mode)
        elif data_type == 'test':
            self._test_dataset = dataset.create_tf_dataset(root_path,
                                                           data_type,
                                                           sample_classes=scope,
                                                           batch_size=self._batch_size,
                                                           loading_mode=loading_mode)
        else:
            raise ValueError(f"Unknown data_type: {data_type}")

    def set_early_stopping_config(self, monitor='val_loss', patience=10, restore_best_weights=True):
        self._early_stopping_config = EarlyStoppingConfig(monitor, patience, restore_best_weights)

    def set_input_layer(self, input_shape):
        self._input_layer = InputLayerConfig(input_shape, self._prefix)

    def set_cnn_layer(self, fn, weights=None, include_top=False, pooling=None, input_shape=None, trainable=False, time_distributed=False):
        self._cnn_layer = CNNLayerConfig(fn, self._prefix, weights, include_top, pooling, input_shape, trainable, time_distributed)

    def add_rnn_layer(self, fn, units):
        self._rnn_layers.append(NNLayerConfig(fn, units, self._prefix))

    def set_output_layer(self, units, activation):
        self._output_layer = DenseConfig(self._prefix, units, activation)

    def set_compile_config(self, optimizer, learning_rate, loss, metrics=None):
        # Set the model compile configuration
        self._compile_config = ModelCompileConfig(optimizer, learning_rate, loss, metrics)

    def gen_stored_model_filename(self):
        return f"{self._prefix}_best_model_{time.time()}.keras"

    def print(self):
        # item_dict = self.items_dict()
        # items = []
        # for name, value in item_dict.items():
        #     if type(value) is list:
        #         for i in range(len(value)):
        #             items.append((f"{name}[{i+1}]", value[i]))
        #     else:
        #         items.append((name, value))
        # df = pd.DataFrame(items, columns=['Component', 'Configuration'])
        #print(df)
        config = [
            ("Input Layer", self._input_layer),
            ("CNN Layer", self._cnn_layer),
            ("RNN Layers", self._rnn_layers),
            ("Dropout", self._dropout),
            ("Output Layer", self._output_layer),
            ("Compile Config", self._compile_config),
            ("Early Stopping Config", self._early_stopping_config),
            ("Store Best Model", self._store_best_model),
            ("Epoch", self._epoch),
            ("Batch Size", self._batch_size)
        ]
        print(config)
        # df = pd.DataFrame(config, columns=['Parameter', 'Value'])
        # display(df.style.hide(axis="index")
        #           .set_properties(**{'text-align': 'left'})
        #           .set_table_styles([
        #               { 'selector': 'th', 'props': [('text-align', 'left'), ('font-weight', 'bold')] }
        #          ]))

