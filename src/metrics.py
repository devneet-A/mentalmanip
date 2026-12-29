from sklearn.metrics import(
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)

def compute_scores(y_true,y_pred):
    return{
        "accuracy" : accuracy_score(y_true,y_pred),
        "precision" : precision_score(y_true,y_pred, zero_division=0),
        "recall" : recall_score(y_true,y_pred,zero_division=0),
        "macro_f1" : f1_score(y_true,y_pred, average = "macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true,y_pred,labels=[0,1]).tolist(),
    }

def print_scores(scores):
    for name,value in scores.items():
        if name == "confusion_matrix":
            print(name,value)
        else: 
            print(name, round(value,3))
        