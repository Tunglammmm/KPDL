# trong file main.py
import preprocessing
import apriori
import fpgrowth

def main():
    # print("== Topic Mining: Apriori & FP-Growth (Python thuần) ==")
    transactions = preprocessing.preprocess_save() 
    # run Apriori (Giảm Support xuống 0.005)
    # apriori.run_apriori(transactions, min_support=0.005, min_confidence=0.6, output_path='results/results_apriori.csv')
    # # run FP-Growth (Giảm Support xuống 0.005)
    # fpgrowth.run_fpgrowth(transactions, min_support=0.005, min_confidence=0.6, output_path='results/results_fpgrowth.csv')
    print("== Done. Check the /results/ folder for CSV outputs ==")

if __name__ == '__main__':
    main()