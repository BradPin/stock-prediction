
import math

class Utils:

    def _make_decision(length, ratio_getter):
        return Utils._make_decision_03(length, ratio_getter)

    def _make_decision_01(length, ratio_getter):
        count = 0

        for i in range(length):

            ratio = ratio_getter(i)

            threshold = 0.03 + 0.001 * i

            if (ratio > threshold):
                count += 1
            elif (ratio < -threshold):
                count -= 1
            else:
                count = 0

            if (count > 2):
                return [0.0, 0.0, 1.0]  # suggested buying
            if (count < -2):
                return [1.0, 0.0, 0.0] # suggested selling

        return [0.0, 1.0, 0.0] # suggested doing nothing
        
    def _make_decision_02(length, ratio_getter):

        buying_threshold_base = 0.02    # 0.03
        buying_threshold_inc = 0.005
        buying_threshold_cap = 0.10     # 0.08
        buying_number = 0
        selling_threshold_base = -0.01
        selling_threshold_inc = -0.0025 # -0.001
        selling_threshold_cap = -0.05
        selling_number = 0

        for i in range(length):

            ratio = ratio_getter(i)

            buying_param = min(buying_threshold_base + buying_threshold_inc * i, buying_threshold_cap)
            selling_param = max(selling_threshold_base + selling_threshold_inc * i, selling_threshold_cap)  # negativ number

            if (ratio > buying_param):
                # If there is x% profit at any day in the furture, buy it.
                buying_number += ratio / buying_param
            elif (ratio < selling_param):
                # It's not suggested to be sold if higher price exist.
                selling_number += ratio / selling_param

        buying_number = min(buying_number / length, 1.0)
        #selling_number = math.pow(1.0 - buying_number, 2) * min(selling_number / length, 1.0)
        selling_number = min(selling_number / length, 1.0)
        idle_number = 1.0 - buying_number - selling_number

        return [selling_number, idle_number, buying_number]

        # if buying_number > 1:
        #     return [0.0, 0.0, 1.0]  # suggested buying
        # elif selling_number > length - 2:
        #     return [1.0, 0.0, 0.0] # suggested selling

        # return [0.0, 1.0, 0.0] # suggested doing nothing
        
    def _make_decision_03(length, ratio_getter):

        handle_fee = 0.005
        daily_wish_rate = 0.015
        buying_number = 0.0
        selling_number = 0.0

        buying_list = []

        for i in range(length):

            ratio = ratio_getter(i)

            if (ratio > 0.0):   # consider to buy
                earn_per_day = (ratio - handle_fee) / (i + 1)
                buying_list.append(min(earn_per_day / daily_wish_rate, 1.0))  # convert to score
            elif (ratio < 0.0): # consider to sell
                pass

        # TODO: not completed yey
        idle_number = 1.0 - buying_number - selling_number

        return [selling_number, idle_number, buying_number]

        # if buying_number > 1:
        #     return [0.0, 0.0, 1.0]  # suggested buying
        # elif selling_number > length - 2:
        #     return [1.0, 0.0, 0.0] # suggested selling

        # return [0.0, 1.0, 0.0] # suggested doing nothing

    # Return: [selling_number, idle_number, buying_number]
    def make_decision_by_price(first_price, price_list):

        def ratio_getter(i):
            return price_list[i] / first_price - 1.0

        return Utils._make_decision(len(price_list), ratio_getter)

    # Return: [selling_number, idle_number, buying_number]
    def make_decision_by_ratio(ratio_list):
        acc_ratio_list = [0,] * len(ratio_list)
        acc_ratio = 1.0
        for i in range(len(ratio_list)):
            acc_ratio *= ratio_list[i]
            acc_ratio_list[i] = acc_ratio

        def ratio_getter(i):
            return acc_ratio_list[i] - 1.0

        return Utils._make_decision(len(ratio_list), ratio_getter)
    
    
    # def convert_ratio_to_decision(ratio_list):
    #     result = Utils.make_decision_by_ratio(ratio_list)
    #     return np.array([result == -1, result == 0, result == 1]).astype(float)

    def restore_ratio_list(normalized_ratio_list):
        return normalized_ratio_list * 0.2 + 0.9