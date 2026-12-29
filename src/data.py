import pandas as pd
DATA_PATH = "data/mentalmanip_con.csv"
SEED = 17 

def load_data(path = DATA_PATH):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["label"]= df["Manipulative"].astype(int)
    return df 

def split_data(df):
    shuffled = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    train_size = int(0.6 * len(shuffled))
    valid_size = int(0.2 * len(shuffled))
    valid_end = train_size + valid_size

    train = shuffled.iloc[:train_size]
    valid = shuffled.iloc[train_size:valid_end]
    test = shuffled.iloc[valid_end:]
    return train, valid, test

if __name__ == "__main__" :
    #if __name__ == "__main__":: runs this part only when you run data.py directly, not when another file imports it. 
    df = load_data()
    print("total dialogues", len(df))

    train,valid,test = split_data(df)
    for name, part in [("Train",train),("Validation",valid),("Test",test)]:
        counts = part["label"].value_counts()
        print(name, len(part), counts.head())
        print(name,len(part),"| label 1:",counts[1],"| label 0:", counts[0])
        print(" first IDs:", part["ID"].head(3).tolist())  