#importing packages 
import pandas as pd 
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report 

#one time NLTK downloads 
nltk.download("stopwords", quiet = True)
nltk.download("wordnes", quiet = True)

#paths  to the data files 
TRAIN_PATH = "lesson 12 NLP/train.txt"
TEST_PATH = "lesson 12 NLP/test.txt"

#helper: gives emotions into numbers
def encode_labels(series: pd.Series) -> pd.Series:
    mapping ={
        "joy":1, "love":1,"suprise":1,
        "fear":0,"anger":0,"sadness":0

    }
    return series.map(mapping).astype("int8")

#clean and lemmatise sentances 
lemmatizer = WordNetLemmatizer()
english_stopwords= set(stopwords.stop("english"))

def text_transformation(text_series: pd.Series)-> list[str]:
    corpus=[]
    for sentance in text_series:
        cleaned = re.sub(r"[^a-zA-Z]", " ",str(sentance)) #keeps lowercase 
        tokens = cleaned.lower().split()
        tokens = [
            lemmatizer.lemmatize(tok)
            for tok in tokens 
            if tok not in english_stopwords
        ]
        corpus.append(" ".join(tokens))
    return corpus




