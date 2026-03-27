import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib

# Function to download NLTK data required for preprocessing
def download_nltk():
    try:
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('punkt', quiet=True)
    except Exception as e:
        print(f"Error downloading NLTK data: {e}")

class FeedbackModelPipeline:
    def __init__(self):
        # We use TF-IDF for representation
        self.vectorizer = TfidfVectorizer(max_features=1500, ngram_range=(1, 2))
        self.models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Naive Bayes": MultinomialNB(),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
        }
        self.best_model = None
        self.best_model_name = ""
        
        # Load stopwords and lemmatizer safely
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            download_nltk()
            self.stop_words = set(stopwords.words('english'))
            
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text):
        """Preprocesses textual data: lowercase, punct removal, stopwords, lemmatization"""
        if pd.isna(text):
            return ""
        # Lowercase
        text = str(text).lower()
        # Remove punctuation
        text = re.sub(r'[^\w\s]', '', text)
        # Tokenize and Lemmatize
        tokens = text.split()
        cleaned_tokens = [self.lemmatizer.lemmatize(word) for word in tokens if word not in self.stop_words]
        return " ".join(cleaned_tokens)

    def prepare_data(self, df):
        """Extracts features using TF-IDF and splits the dataset"""
        # Apply text cleaning
        df['cleaned_text'] = df['feedback_text'].apply(self.clean_text)
        
        # TF-IDF Vectorization
        X = self.vectorizer.fit_transform(df['cleaned_text'])
        y = df['difficulty_label']
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        return (X_train, X_test, y_train, y_test), y.unique()

    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        """Trains multiple models and returns evaluation metrics"""
        results = {}
        best_f1 = 0
        
        for name, model in self.models.items():
            # Train the model
            model.fit(X_train, y_train)
            
            # Predict on test set
            y_pred = model.predict(X_test)
            
            # Compute classification metrics (weighted for multi-class)
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            # Save results
            results[name] = {
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "confusion_matrix": cm,
                "classification_report": classification_report(y_test, y_pred, zero_division=0, output_dict=True),
                "model": model
            }
            
            # Identify the best model based on F1-Score
            if f1 > best_f1:
                best_f1 = f1
                self.best_model = model
                self.best_model_name = name
                
        return results

    def save_model(self, path="best_model.pkl", vec_path="vectorizer.pkl"):
        """Saves the best model and vectorizer for deployment"""
        if self.best_model:
            joblib.dump(self.best_model, path)
            joblib.dump(self.vectorizer, vec_path)
            
    def load_model(self, path="best_model.pkl", vec_path="vectorizer.pkl"):
        """Loads a saved model and vectorizer"""
        self.best_model = joblib.load(path)
        self.vectorizer = joblib.load(vec_path)
        
    def predict(self, text):
        """Single prediction API"""
        if not self.best_model or not self.vectorizer:
            raise ValueError("Model or vectorizer not loaded.")
        
        cleaned = self.clean_text(text)
        vec = self.vectorizer.transform([cleaned])
        return self.best_model.predict(vec)[0]
