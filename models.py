

# math
from types import ModuleType
import numpy as np

# keras
from keras import models
from keras import backend as K
from keras.models import Sequential
from keras.layers.core import Dense, Dropout, Activation
from keras.layers import Conv1D, MaxPooling1D, Flatten, Conv1D
from keras.optimizers import SGD, Adam
# from keras.utils import np_utils
# from keras.datasets import mnist


# A pre-built sequential model for sotck prediction
class StockModel:

    # define network structure
    model = None

    def __init__(self, input_shape, output_length, type):

        K.clear_session()

        self.model = Sequential(name='StockModel')

        if (type == 'Trend'):
            self._use_trend_model(input_shape, output_length)

            # set configurations
            self.model.compile(loss='mean_squared_error',
                        optimizer='adamax', metrics=['accuracy'])

        elif (type == 'Decision'):
            self._use_decision_model(input_shape, output_length)

            # set configurations
            self.model.compile(loss='categorical_crossentropy',
                        optimizer='adamax', metrics=['accuracy'])
        else:
            raise NameError('There is no such type %s'%(type))

        # self.model.summary()
        
    def __del__(self):
        if self.model is not None:
            del self.model

    def _use_trend_model(self, input_shape, output_length):

        self.model.add(Conv1D(16, 5, activation='linear', input_shape=input_shape))
        self.model.add(MaxPooling1D(2))
        self.model.add(Conv1D(32, 5, activation='linear'))
        self.model.add(Conv1D(32, 5, activation='relu'))
        self.model.add(MaxPooling1D(2))
        self.model.add(Conv1D(64, 5, activation='linear'))
        self.model.add(Conv1D(64, 5, activation='relu'))
        self.model.add(Flatten())
        self.model.add(Dense(units=300, activation='linear'))
        self.model.add(Dense(units=300, activation='relu'))
        self.model.add(Dense(units=output_length, activation='linear'))

    def _use_decision_model(self, input_shape, output_length):

        self.model.add(Conv1D(16, 5, activation='linear', input_shape=input_shape))
        self.model.add(Conv1D(16, 5, activation='linear'))
        self.model.add(MaxPooling1D(2))
        self.model.add(Conv1D(16, 3, activation='linear'))
        self.model.add(Conv1D(16, 3, activation='linear'))
        self.model.add(MaxPooling1D(2))
        self.model.add(Conv1D(16, 3, activation='linear'))
        self.model.add(Conv1D(16, 3, activation='linear'))
        # self.model.add(MaxPooling1D(2))
        # self.model.add(Conv1D(32, 5, activation='linear'))
        # self.model.add(Conv1D(32, 5, activation='linear'))
        # self.model.add(MaxPooling1D(2))
        # self.model.add(Conv1D(32, 5, activation='linear'))
        # self.model.add(Conv1D(32, 5, activation='linear'))
        self.model.add(Flatten())
        self.model.add(Dense(units=300, activation='relu'))
        self.model.add(Dense(units=output_length, activation='softmax'))

    def fit(self, input, output, batch_size, epochs, verbose=1):

        self.model.fit(input, output, batch_size, epochs, verbose=verbose)

    def evaluate(self, input, output):

        eval = self.model.evaluate(input, output)

        print('Training accuracy:', eval[1])

    def predict_multi_data(self, inputs):
        
        return self.model.predict(inputs)

    def predict_single_data(self, input):

        return self.model.predict(np.stack([input]))[0]

    def load_from_file(self, file_name):
        self.model = models.load_model(file_name)

    def save_to_file(self, file_name):
        self.model.save(file_name)

    def print_summary(self):
        self.model.summary()