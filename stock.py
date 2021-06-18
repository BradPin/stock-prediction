
from datetime import date
from datetime import timedelta
from os import path

from pandas_datareader import data

import numpy as np

# keras
from keras import models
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
    field_list = ['High', 'Low', 'Open', 'Close', 'Adj Close', 'Volume']
    price_field_list = ['High', 'Low', 'Open', 'Close', 'Adj Close']
    volume_field_list = ['Volume']
    main_field = 'Adj Close'

    # Public values
    max_price = 0
    min_price = 0
    max_volume = 0
    min_volume = 0
    data_length = 0

    # Private variables
    history_data = None         # initialized in __init__
    default_start_date = None
    default_end_date = None

    def __init__(self, stock_id, nation='TW'):
        
        self.setup(stock_id, nation)

        self.default_start_date = date(2006, 1, 1)
        self.default_end_date = date.today()

        # Preload the whole stock history
        self.history_data = pdr.DataReader(
            str(self.stock_id) + '.' + self.nation,
            'yahoo', 
            start=self.default_start_date, 
            end=self.default_end_date)

        # Normalize price data
        self.max_price = self.history_data[self.price_field_list].max().max()
        self.min_price = self.history_data[self.price_field_list].min().min()
        self.history_data[self.price_field_list] = self.history_data[self.price_field_list] / (self.max_price - self.min_price)
        
        # Normalize volume data
        self.max_volume = self.history_data[self.volume_field_list].max().max()
        self.min_volume = self.history_data[self.volume_field_list].min().min()
        self.history_data[self.volume_field_list] = self.history_data[self.volume_field_list] / (self.max_volume - self.min_volume)

        # Old normalize approach
        # self.history_data = self.history_data.apply(lambda x: x / (np.max(x) - np.min(x)))

        # Add index colume for easily manipulating
        self.history_data['Index'] = range(len(self.history_data))

        # Preserve the data length
        self.data_length = len(self.history_data)

    def setup(self, stock_id, nation):
        self.nation = nation
        self.stock_id = stock_id

    def restore_price(self, v):
        
        return v * (self.max_price - self.min_price) + self.min_price

    # internal data handling
    def _get_first_exist_date(self, date):

        available_date = date
        while (not (self.history_data.index == str(available_date)).any()):
            
            available_date += timedelta(1)
            if (available_date > self.default_end_date):
                # There is no legal date
                print("Input date is not available")
                return None

        return available_date

    # internal data handling
    def _get_last_exist_date(self, date):

        available_date = date
        while (not (self.history_data.index == str(available_date)).any()):
            
            available_date -= timedelta(1)
            if (available_date < self.default_start_date):
                # There is no legal date
                print("Input date is not available")
                return None

        return available_date

    # internal data handling
    def _get_range_data(self, start_date=None, end_date=None):

        if not start_date:
            start_date = self.default_start_date

        if not end_date:
            end_date = self.default_end_date

        start_date = self._get_first_exist_date(start_date)
        end_date = self._get_last_exist_date(end_date)

        start_index = self.history_data.at[str(start_date), 'Index']
        end_index = self.history_data.at[str(end_date), 'Index']

        return self.history_data[start_index:end_index]

    def _convert_to_training_data(self, data, main_field_only):

        if (main_field_only):
            return data[self.main_field].to_numpy()

        return np.stack([data[field].to_numpy() for field in self.field_list], axis=1)


    def get_data_with_start_date(self, start_date, count, main_field_only):

        data = self._get_range_data(start_date=start_date)[:count]

        return self._convert_to_training_data(data, main_field_only)

    def get_data_with_end_date(self, end_date, count, main_field_only):

        data = self._get_range_data(end_date=end_date)[-count:]
        
        return self._convert_to_training_data(data, main_field_only)


    # This function return series of stock data for training or evaluation
    # start_date: (datetime) the start date of first data
    # fit_length: (int) the length of each data
    # period: (int) the interval of start dates of each data
    # count: (int) data count
    def get_training_data(self, start_date, fit_length, eval_length, period, count):

        orig_data_list = self._get_range_data(start_date)

        data_source_count = len(orig_data_list)
        required_data_count = period * count + fit_length + eval_length

        # Only keep necessary data and drop others
        if (required_data_count <= data_source_count):
            data_list = orig_data_list[0:required_data_count]
        else:
            required_data_count = data_source_count

        # Array of final output
        data_list_all_field = []
        data_list_certain_field = []

        for i in range(count):
            fit_range = (i * period, i * period + fit_length)
            eval_range = (fit_range[1], fit_range[1] + eval_length)
            
            if eval_range[1] > data_source_count:
                # The index is out of range
                break
            
            # data_all = np.stack([data_list[field][fit_range[0]:fit_range[1]].to_numpy() for field in self.field_list], axis=1)
            data_all = self._convert_to_training_data(data_list[fit_range[0]:fit_range[1]], False)
            data_list_all_field.append(data_all)

            # data_field = data_list[self.main_field][eval_range[0]:eval_range[1]].to_numpy()
            data_field = self._convert_to_training_data(data_list[eval_range[0]:eval_range[1]], True)
            data_list_certain_field.append(data_field)

        data_array_all_field = np.stack(data_list_all_field, axis=0)
        data_array_certain_field = np.stack(data_list_certain_field, axis=0)

        return (data_array_all_field, data_array_certain_field, orig_data_list.axes[0][required_data_count])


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
        self.model.add(Conv1D(32, 5, activation='relu'))
        self.model.add(MaxPooling1D(2))
        self.model.add(Conv1D(32, 5, activation='relu'))
        self.model.add(Conv1D(32, 5, activation='relu'))
        self.model.add(Flatten())
        self.model.add(Dense(units=output_length, activation='relu'))

    def fit(self, input, output, batch_size, epochs):

        self.model.fit(input, output, batch_size, epochs)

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


def main():

    # Settings
    STOCK_ID = 3037
    TRAINING_DATE = date(2006, 1, 1)
    FIT_LENGTH = 500
    EVAL_LEGNTH = 30
    PERIOD = 2
    COUNT = 1200
    BATCH_SIZE = 20
    EPOCHS = 500

    PREDICT_DATE = date.today()

    data_source = DataSource(STOCK_ID)

    test_data = data_source.get_training_data(
        start_date=TRAINING_DATE, 
        fit_length=FIT_LENGTH, 
        eval_length=EVAL_LEGNTH, 
        period=PERIOD, 
        count=COUNT )

    input_shape = test_data[0].shape[1:]
    output_length = test_data[1].shape[1]

    print('Final date:', test_data[2])

    model = StockModel(input_shape, output_length)

    str = input('Load existing model?(Y/n)')
    do_model_fitting = True
    model_file_name = './model/model%d_%s_%d_%d_%d_%d_%d_%d.mdl'%(STOCK_ID, TRAINING_DATE, FIT_LENGTH, EVAL_LEGNTH, PERIOD, COUNT, BATCH_SIZE, EPOCHS)
    if (str.lower() != 'n'):
        if (path.exists(model_file_name)):
            model.load_from_file(model_file_name)
            do_model_fitting = False
        else:
            print('Failed to find existing model, run fitting process instead.')
    
    if (do_model_fitting):
        model.fit(test_data[0], test_data[1], batch_size=BATCH_SIZE, epochs=EPOCHS)
        model.evaluate(test_data[0], test_data[1])
        str = input('Save model?(Y/n)')
        if (str.lower() != 'n'):
            model.save_to_file(model_file_name)

    def plot_result(prediction, ground_truth=None):
        if (prediction is not None):
            plt.plot(data_source.restore_price(prediction), label='Prediction')
        if (ground_truth is not None):
            plt.plot(data_source.restore_price(ground_truth), label='Ground Truth')
        plt.legend()
        plt.show()

    while (True):
        str = input('Select an index(0 to %d, n=next):'%(COUNT-1))
        if (str == '' or str.lower() == 'n'):
            break
        #model.predict_and_compare_single_data(test_data[0], test_data[1], int(str))
        prediction = model.predict_multi_data(test_data[0])
        ground_truth = test_data[1]
        index = int(str)
        plot_result(prediction[index], ground_truth[index])
    
    # Evaluate the performance of prediction
    while (True):
        str = input('Select date to evalution(n=next)')
        if (str == '' or str.lower() == 'n'):
            break
        try:
            evalute_date = date.fromisoformat(str)
        except:
            print('Cannot convert input string to date, please input again.')
        else:
            evalute_input = data_source.get_data_with_end_date(evalute_date, FIT_LENGTH, False)
            evalute_ground_truth = data_source.get_data_with_start_date(evalute_date, EVAL_LEGNTH, True)
            # model.predict_and_compare(evalute_input, evalute_ground_truth)
            prediction = model.predict_single_data(evalute_input)
            plot_result(prediction, evalute_ground_truth)
    
    # Actual prediction
    predict_input = data_source.get_data_with_end_date(PREDICT_DATE, FIT_LENGTH, False)
    # model.predict(predict_input)
    prediction = model.predict_single_data(predict_input)
    plot_result(prediction)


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