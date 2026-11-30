from config import *



def break_name(d):
    for n, a, b in BREAKS:
        if a <= d <= b:
            return n
    return None