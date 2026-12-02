"""
Visualization helper functions for experiments.
"""
from IPython.display import display, Markdown
import matplotlib.pyplot as plt

def print_report(df, title=''):
    styled_df = (df.style.hide()
                 .set_properties(**{'text-align': 'center'})
                 .set_table_styles([
                     { 'selector': 'th', 'props': [('text-align', 'center'), ('font-weight', 'bold')] }
                 ])
                )
    
    if len(title) > 0:
        display(Markdown(f'__{title}__'))
    display(styled_df)
    
class Line(object):
    def __init__(self, data, label):
        self.data = data
        self.label = label

class Lines(object):
    def __init__(self, title, lines, xlabel, ylabel):
        self._title = title
        self._lines = lines
        self._xlabel = xlabel
        self._ylable = ylabel

    def plot(self, ax):
        for line in self._lines:
            ax.plot(line.data, label=line.label)

        ax.set_xlabel(self._xlabel)
        ax.set_ylabel(self._ylable)
        ax.legend()

def plot_twins_multiple_line_chart(lines):
    _, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    for i in range(2):
        lines[i].plot(axes[i])

    plt.tight_layout()
    plt.show()
    

def plot_training_history(history):
    # plot accuracy
    # Training Accuracy
    train_acc = Line(history['accuracy'], 'Training Accuracy')
    # Validation Accuracy
    val_acc = Line(history['val_accuracy'], 'Validation Accuracy')
    acc_lines = Lines('Accuracy Trend',
                      lines=[train_acc, val_acc],
                      xlabel='Epoch',
                      ylabel='Accuracy')
    
    # plot loss
    # Training Loss
    train_loss = Line(history['loss'], 'Training Loss')
    # Validation Loss
    val_loss = Line(history['val_loss'], 'Validation Loss')
    loss_lines = Lines('Loss Trend',
                       lines=[train_loss, val_loss],
                       xlabel='Epoch',
                       ylabel='Loss')

    plot_twins_multiple_line_chart([acc_lines, loss_lines])