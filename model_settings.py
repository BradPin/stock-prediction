
from datetime import date
from os import path

class ModelSettings:

    version = 'v0.0.4'
    
    TRAINING_DATE = date(2006, 1, 1)
    EVALUATION_DATE = date(2018, 11, 16)
    
    FIT_LENGTH = 150
    EVAL_LEGNTH = 20
    PERIOD = 1
    COUNT = 3000
    BATCH_SIZE = 20
    EPOCHS = 2000
    
    STOCK_ID_LIST = [2330, 2454, 3037, 3034, 2379, 8046, 6213, 3105]


    def get_save_name(stock_id, begin_date, end_date):

        build_date = date.today()

        # return './model/model%d_%s_%s_%s_%s.mdl'%(stock_id, begin_date, end_date, build_date, ModelSettings.version)
        return './model/model%d_%s.mdl'%(stock_id, ModelSettings.version)
        
    def get_load_name(stock_id):
        """ It should parse existing models and choose the nearest one """
        
        build_date = date.today()

        return './model/model%d_%s.mdl'%(stock_id, ModelSettings.version)
