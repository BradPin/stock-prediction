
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

### Automatically build all stock models while running ###
class ModelBuilder:

    #STOCK_ID = 2454
    training_date = date(2006, 1, 1)
    fit_length = 150
    eval_length = 20
    period = 1
    count = 3500
    batch_size = 20
    epochs = 2000

    stock_id_list = [2330, 2454, 3037, 3034, 2379, 8046, 6213, 3105]

    version = 'v0.0.2'
    
    def __init__(self) -> None:
        pass

    def run_stock(self, stock_id):

        build_date = date.today()

        print('\n========================= Ready to build %d model in %s =========================\n'%(stock_id, build_date))

        data_manager = DataManager(stock_id)

        test_data = data_manager.get_training_data(
            start_date=self.training_date, 
            fit_length=self.fit_length, 
            eval_length=self.eval_length, 
            period=self.period, 
            count=self.count )

        input_shape = test_data[0].shape[1:]
        output_length = test_data[1].shape[1]

        ### setup training model structure ###
        model = StockModel(input_shape, output_length)

        ### train model ###
        model_file_name = './model/model%d_%s_%s_%s.mdl'%(stock_id, self.training_date, build_date, self.version)
        
        model.fit(test_data[0], test_data[1], batch_size=self.batch_size, epochs=self.epochs, verbose=1)
        model.evaluate(test_data[0], test_data[1])
        model.save_to_file(model_file_name)

        print('Training model is saved to %s'%(model_file_name))

        del model
        del data_manager

    def start(self):

        while (True):
            for stock_id in self.stock_id_list:
                try:
                    self.run_stock(stock_id)
                except:
                    print('An error occurs while executing stock %d. Skipped!'%(stock_id))
                time.sleep(30)
            time.sleep(300)


if __name__ == '__main__':

    builder = ModelBuilder()
    builder.start()

