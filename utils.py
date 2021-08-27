
import math

class Utils:

    def _make_decision(ratio_list):
        return Utils._make_decision_04(ratio_list)

    def _make_decision_01(ratio_list):
        count = 0

        for i in range(len(ratio_list)):

            ratio = ratio_list[i]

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
        
    def _make_decision_02(ratio_list):

        buying_threshold_base = 0.02    # 0.03
        buying_threshold_inc = 0.005
        buying_threshold_cap = 0.10     # 0.08
        buying_number = 0
        selling_threshold_base = -0.01
        selling_threshold_inc = -0.0025 # -0.001
        selling_threshold_cap = -0.05
        selling_number = 0

        length = len(ratio_list)

        for i in range(length):

            ratio = ratio_list[i]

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
        
    def _make_decision_03(ratio_list):

        handle_fee = 0.006
        daily_wish_rate = 0.015
        buying_number = 0.0
        buying_used_prior = 2
        selling_number = 0.0
        sell_counting_day = 5


        length = len(ratio_list)

        if (length < 5):
            raise ValueError
            
        buying_list = []
        lose_indicator = 0.0

        for i in range(length):

            ratio = ratio_list[i]

            # consider to buy
            if (ratio > 0.0):   
                earn_per_day = (ratio - handle_fee) / (i + 1)
                buying_list.append(min(max(earn_per_day / daily_wish_rate, 0.0), 1.0))  # convert to score
            
            # consider to sell
            if (i < sell_counting_day):
                lose_indicator += -ratio * 20.0 / (i + 1)
            
        selling_number = min(max(lose_indicator, 0.0), 1.0)
        
        if len(buying_list) > buying_used_prior:
            buying_number = buying_list[buying_used_prior]
            buying_number = min(buying_number, 1.0 - selling_number)  # limit the sum of sell/buy number

        idle_number = 1.0 - buying_number - selling_number
        
        return [selling_number, idle_number, buying_number]
        
    def _make_decision_04(ratio_list):
        
        length = len(ratio_list)

        if (length < 1):
            raise ValueError

        avg_rate = 0.0

        for i in range(length):
            avg_rate += ratio_list[i] / (i + 1)

        avg_rate /= length

        selling_number = min(avg_rate * -100.0, 1.0) if avg_rate < 0.0 else 0.0
        buying_number = min(avg_rate * 100.0, 1.0) if avg_rate > 0.0 else 0.0
        idle_number = 1.0 - buying_number - selling_number

        return [selling_number, idle_number, buying_number]

    # Return: [selling_number, idle_number, buying_number]
    def make_decision_by_price(first_price, price_list):

        ratio_list = [x / first_price - 1.0 for x in price_list]

        return Utils._make_decision(ratio_list)

    # Return: [selling_number, idle_number, buying_number]
    def make_decision_by_ratio(ratio_list):
        acc_ratio_list = [0,] * len(ratio_list)
        acc_ratio = 1.0
        for i in range(len(ratio_list)):
            acc_ratio *= ratio_list[i]
            acc_ratio_list[i] = acc_ratio

        acc_ratio_list = [x - 1.0 for x in acc_ratio_list]

        return Utils._make_decision(acc_ratio_list)
    
    
    # def convert_ratio_to_decision(ratio_list):
    #     result = Utils.make_decision_by_ratio(ratio_list)
    #     return np.array([result == -1, result == 0, result == 1]).astype(float)

    def restore_ratio_list(normalized_ratio_list):
        return normalized_ratio_list * 0.2 + 0.9

    def make_decision_by_d(d_list):

        if (len(d_list)) < 5:
            return 0

        decision = 0
        d_value = d_list[-1]

        if (d_value < 0.2):
            decision = 1
            # Make sure this d_value is the smallest value in these days
            for i in range(-2, -6):
                if (d_list[i] < d_value):
                    decision = 0
                    break
        elif (d_value > 0.8):
            decision = -1
            # Make sure this d_value is the largest value in these days
            for i in range(-2, -6):
                if (d_list[i] > d_value):
                    decision = 0
                    break

        return decision


