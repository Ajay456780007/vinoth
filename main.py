# from Sub_Functions.Read_data import Read_data
from Sub_Functions.Analysis import Analysis

DB = ["AFDB", "LFM"]

for i in range(len(DB)):
    # Preprocessing the data
    # Read_data(DB[i])

    TP = Analysis(DB[i])

    # TP.COMP_Analysis()

    TP.PERF_Analysis()
