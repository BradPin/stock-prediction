
from datetime import datetime
from datetime import date
from datetime import timedelta

from pandas_datareader import data

import numpy as np

# keras
from keras.models import Sequential
from keras.layers.core import Dense, Dropout, Activation
from keras.layers import Conv1D, MaxPooling1D, Flatten, Conv1D
from keras.optimizers import SGD, Adam
from keras.utils import np_utils
from keras.datasets import mnist

# get data
import pandas as pd
import pandas_datareader as pdr

# visual
import matplotlib.pyplot as plt

class DataSource:

    # Settings (with default value)
    nation = 'TW'
    stock_id = 2330
    # training_start_date = datetime(2015, 1, 1)       # The format should be '%Y-%m-%d"
    # training_end_date = datetime(2019, 12, 31)
    field_list = ['High', 'Low', 'Open', 'Close', 'Adj Close', 'Volume']
    main_field = 'Adj Close'

    # Private variables
    # DATE_FORMAT = '%Y-%m-%d'

    def __init__(self, stock_id, nation='TW'):
        self.setup(stock_id, nation)

    def setup(self, stock_id, nation):
        self.nation = nation
        self.stock_id = stock_id

    # This function return series of stock data for training or evaluation
    # start_date: (datetime) the start date of first data
    # fit_length: (int) the length of each data
    # period: (int) the interval of start dates of each data
    # count: (int) data count
    def get_data(self, start_date, fit_length, eval_length, period, count):

        # Read all history data those are possibly be used
        data_list = pdr.DataReader(
            str(self.stock_id) + '.' + self.nation,
            'yahoo', 
            start=start_date, 
            end=date.today())

        data_source_count = len(data_list)
        required_data_count = period * count + fit_length + eval_length

        # Only keep necessary data and drop others
        if (required_data_count <= data_source_count):
            #data_list = data_list.drop(range(required_data_count, data_source_count - 1), axis=0)
            data_list = data_list[0:required_data_count]

        # Normalize the data
        data_list = data_list.apply(lambda x: x / (np.max(x) - np.min(x)))

        # Array of final output
        data_list_all_field = []
        data_list_certain_field = []

        for i in range(count):
            fit_range = (i * period, i * period + fit_length)
            eval_range = (fit_range[1], fit_range[1] + eval_length)
            
            if eval_range[1] > data_source_count:
                # The index is out of range
                break
            
            data_all = np.stack([data_list[field][fit_range[0]:fit_range[1]].to_numpy() for field in self.field_list], axis=1)
            data_list_all_field.append(data_all)

            data_field = data_list[self.main_field][eval_range[0]:eval_range[1]].to_numpy()
            data_list_certain_field.append(data_field)

        data_array_all_field = np.stack(data_list_all_field, axis=0)
        data_array_certain_field = np.stack(data_list_certain_field, axis=0)

        return (data_array_all_field, data_array_certain_field)


# A pre-built sequential model for sotck prediction
class StockModel:

    # define network structure
    model = Sequential()

    def __init__(self, input_shape, output_length):

        self._use_conv1d_model(input_shape, output_length)

        # set configurations
        self.model.compile(loss='mean_squared_error',
                    optimizer='adamax', metrics=['accuracy'])

        self.model.summary()

    def _use_conv1d_model(self, input_shape, output_length):

        self.model.add(Conv1D(16, 5, activation='relu', input_shape=input_shape))
        self.model.add(MaxPooling1D(2))
        self.model.add(Conv1D(32, 5, activation='relu'))
        self.model.add(MaxPooling1D(2))
        self.model.add(Conv1D(32, 5, activation='relu'))
        self.model.add(Flatten())
        self.model.add(Dense(units=500, activation='relu'))
        self.model.add(Dense(units=output_length, activation='softmax'))

    def _use_dense_model(self, input_shape, output_length):

        self.model.add(Flatten(input_shape=input_shape))
        self.model.add(Dense(units=500, activation='relu'))
        self.model.add(Dense(units=500, activation='relu'))
        self.model.add(Dense(units=500, activation='relu'))
        self.model.add(Dense(units=500, activation='relu'))
        self.model.add(Dense(units=500, activation='relu'))
        self.model.add(Dense(units=500, activation='relu'))
        self.model.add(Dense(units=output_length, activation='relu'))

    def fit(self, input, output, batch_size, epochs):

        self.model.fit(input, output, batch_size, epochs)

    def evaluate(self, input, output):

        eval = self.model.evaluate(input, output)

        print('Training accuracy:', eval[1])

        predict_output = self.model.predict(input)

        #print('Predicted output:', predict_output)
        #print('Original output:', output)

        plt.plot(predict_output[0])
        plt.plot(output[0])
        plt.show()


def main():

    # Settings
    FIT_LENGTH = 150
    EVAL_LEGNTH = 20
    PERIOD = 10
    COUNT = 300
    BATCH_SIZE = 10
    EPOCHS = 500

    data_source = DataSource(2330)

    test_data = data_source.get_data(
        start_date=datetime(2006, 1, 1), 
        fit_length=FIT_LENGTH, 
        eval_length=EVAL_LEGNTH, 
        period=PERIOD, 
        count=COUNT )

    input_shape = test_data[0].shape[1:]
    output_length = test_data[1].shape[1]

    model = StockModel(input_shape, output_length)
    model.fit(test_data[0], test_data[1], batch_size=BATCH_SIZE, epochs=EPOCHS)
    model.evaluate(test_data[0], test_data[1])

    print("=====END=====")


def test():

    data_list = pdr.DataReader("2330.TW","yahoo", start="2006-01-01", end="2006-02-01")
    data_list['Index'] = np.arange(data_list.shape[0])
    
    field_list = ['High', 'Low', 'Open', 'Close', 'Adj Close', 'Volume']
    output_list = np.stack([data_list[field].to_numpy() for field in field_list], axis=1)

    plt.style.use('ggplot')
    #data_list['Adj Close'].plot(figsize=(12, 8))
    data_list.plot(x='Index', y='Open')
    plt.show()
    

    # row = index=np.arange(1000)
    # col = np.random.randn(1000) + 0.01

    # data = pd.Series(col, row)
    # data_sum = data.cumsum()
    # data_sum.plot()
    # plt.show()

    print("End")



if __name__ == '__main__':
    main()