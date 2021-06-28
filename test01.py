

class Test:
    x=100

    def __init__(self):
        #self.x = 200
        self.x += 200



if __name__ == '__main__':

    Test.x += 70
    t = Test()

    t.x += 6
    Test.x += 7
    s = Test()

    print(t.x)
    print(Test.x)
    print(s.x)