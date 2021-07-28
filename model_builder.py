
# system
import time
from datetime import date, datetime
from datetime import timedelta
from os import path

# math
import numpy as np

# lib
from data_manager import DataManager
from models import StockModel
from model_settings import ModelSettings

### Automatically build all stock models while running ###
class ModelBuilder:
    
    def __init__(self) -> None:
        self.training_start_date = ModelSettings.TRAINING_START_DATE
        self.training_end_date = ModelSettings.TRAINING_END_DATE
        self.fit_length = ModelSettings.FIT_LENGTH
        self.eval_length = ModelSettings.EVAL_LEGNTH
        self.period = ModelSettings.PERIOD
        # self.count = ModelSettings.COUNT
        self.batch_size = ModelSettings.BATCH_SIZE
        self.epochs = ModelSettings.EPOCHS if not ModelSettings.DEBUG_MODE else 1
        self.stock_id_list = ModelSettings.STOCK_ID_LIST

    def run_trend(self, stock_id):

        build_date = date.today()

        print('\n========================= Building %s model in %s =========================\n'%(stock_id, build_date))

        data_manager = DataManager(stock_id)

        test_data = data_manager.get_training_and_evaluation_data(
            start_date=self.training_start_date, 
            end_date=self.training_end_date,
            fit_length=self.fit_length, 
            eval_length=self.eval_length, 
            period=self.period, 
            output_type='Trend',
            count=None 
            )

        if test_data == None:
            print('This request date for this stock is not available. Just skipped!')
            return

        input_shape = test_data[0].shape[1:]
        output_length = test_data[1].shape[1]

        ### setup training model structure ###
        model = StockModel(input_shape, output_length, type='Trend')

        ### train model ###
        end_date = test_data[2][-1].date()
        model_file_name = ModelSettings.get_save_name(stock_id, self.training_start_date, end_date)
        
        model.fit(test_data[0], test_data[1], batch_size=self.batch_size, epochs=self.epochs, verbose=0)
        model.evaluate(test_data[0], test_data[1])
        model.save_to_file(model_file_name)

        print('Done! Training model is saved to %s'%(model_file_name))

        del model
        del data_manager

    def run_decision(self, stock_id):

        build_date = date.today()

        print('\n========================= Building %s model in %s =========================\n'%(stock_id, build_date))

        data_manager = DataManager(stock_id)

        test_data = data_manager.get_training_and_evaluation_data(
            start_date=self.training_start_date, 
            end_date=self.training_end_date,
            fit_length=self.fit_length, 
            eval_length=self.eval_length, 
            period=self.period, 
            output_type='Decision', 
            count=None,
            )

        if test_data == None:
            print('This request date for this stock is not available. Just skipped!')
            return

        input_shape = test_data[0].shape[1:]
        output_length = test_data[1].shape[1]

        ### setup training model structure ###
        model = StockModel(input_shape, output_length, type='Decision')

        if ModelSettings.DEBUG_MODE:
            model.print_summary()

        ### train model ###
        end_date = test_data[2][-1].date()
        model_file_name = ModelSettings.get_save_name(stock_id, self.training_start_date, end_date)
        
        model.fit(test_data[0], test_data[1], batch_size=self.batch_size, epochs=self.epochs, verbose=1)
        model.evaluate(test_data[0], test_data[1])
        model.save_to_file(model_file_name)

        print('Done! Training model is saved to %s'%(model_file_name))

        del model
        del data_manager

    def start(self):

        if (ModelSettings.MODEL_TYPE == 'Trend'):
            run_stock = self.run_trend
        elif (ModelSettings.MODEL_TYPE == 'Decision'):
            run_stock = self.run_decision

        for stock_id in self.stock_id_list:
            if ModelSettings.DEBUG_MODE:
                run_stock(stock_id)
            else:
                try:
                    run_stock(stock_id)
                except:
                    print('An error occurs while executing stock %s. Skipped!'%(stock_id))
            time.sleep(5 if not ModelSettings.DEBUG_MODE else 1)


if __name__ == '__main__':

    builder = ModelBuilder()
    builder.start()

