from data import load_data, split_data  
from metrics import compute_scores,print_scores

df = load_data()
train,valid,test = split_data(df)

y_true = test["label"].tolist()
y_pred = [1]*len(y_true)    

scores = compute_scores(y_true,y_pred)
print_scores(scores)