import matplotlib
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib as plt
matplotlib.use('Agg')



def main():
    data = pd.read_csv('bikes_rent.csv')
    print(data.corr())
    sns.heatmap(data.corr())
    plt.show()


if __name__ == '__main__':
    main()
