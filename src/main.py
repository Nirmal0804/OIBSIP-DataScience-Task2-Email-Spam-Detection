import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string
import re
import joblib
import os
import sys

def load_dataset(filepath):
    print("\n" + "="*40)
    print("--- Phase 2: Load Dataset ---")
    if not os.path.exists(filepath):
        print(f"Error: Dataset not found at {filepath}")
        return None
    # Use latin-1 to handle typical encoding issues in spam datasets (like UCI)
    df = pd.read_csv(filepath, encoding='latin-1')
    
    print(f"Dataset Shape: {df.shape}")
    print(f"Column Names: {df.columns.tolist()}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nLast 5 rows:")
    print(df.tail())
    return df

def dataset_understanding(df, label_col):
    print("\n" + "="*40)
    print("--- Phase 3: Dataset Understanding ---")
    print("\n[Dataset Information]")
    # Cannot just do df.info() directly to console without capturing, it prints directly but it's fine
    df.info()
    
    print("\n[Statistical Summary]")
    print(df.describe(include='all'))
    
    print("\n[Missing Values]")
    print(df.isnull().sum())
    
    print("\n[Duplicate Rows]")
    print(f"Total Duplicates: {df.duplicated().sum()}")
    
    print("\n[Data Types]")
    print(df.dtypes)
    
    if label_col in df.columns:
        print("\n[Class Distribution]")
        print(df[label_col].value_counts())
    else:
        print(f"\nTarget column '{label_col}' not found.")

def data_cleaning(df):
    print("\n" + "="*40)
    print("--- Phase 4: Data Cleaning ---")
    
    # We will assume a flexible naming (v1=label, v2=text or Category=label, Message=text)
    # Let's standardize to 'label' and 'text'
    if 'v1' in df.columns and 'v2' in df.columns:
        df.rename(columns={'v1': 'label', 'v2': 'text'}, inplace=True)
    elif 'Category' in df.columns and 'Message' in df.columns:
        df.rename(columns={'Category': 'label', 'Message': 'text'}, inplace=True)
    
    # Remove any extra columns like 'Unnamed: 2' etc. commonly found in spam datasets
    cols_to_keep = ['label', 'text']
    extra_cols = [col for col in df.columns if col not in cols_to_keep]
    if extra_cols:
        print(f"Removing unnecessary columns: {extra_cols}")
        df.drop(columns=extra_cols, inplace=True)
    
    initial_shape = df.shape
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    
    print(f"Shape before cleaning: {initial_shape}")
    print(f"Shape after removing missing/duplicates: {df.shape}")
    
    # Ensure label is binary (ham=0, spam=1) if it's text
    if df['label'].dtype == 'object':
        df['label'] = df['label'].str.lower().map({'ham': 0, 'spam': 1})
        # If there are any unmapped, we might have NaNs, drop them
        df.dropna(subset=['label'], inplace=True)
    
    print("Columns standardized to 'label' and 'text'.")
    return df

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    # Convert to lowercase
    text = text.lower()
    # Remove special characters, numbers and punctuations
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Tokenize
    tokens = nltk.word_tokenize(text)
    # Remove stopwords and apply stemming
    processed_tokens = [stemmer.stem(word) for word in tokens if word not in stop_words]
    return " ".join(processed_tokens)

def text_preprocessing(df):
    print("\n" + "="*40)
    print("--- Phase 5: Text Preprocessing ---")
    print("Applying preprocessing (lowercase, punctuation/number removal, tokenization, stopword removal, stemming)...")
    df['clean_text'] = df['text'].apply(preprocess_text)
    print("Sample processed text:")
    print(df[['text', 'clean_text']].head())
    return df

def feature_extraction(df):
    print("\n" + "="*40)
    print("--- Phase 6: Feature Extraction ---")
    print("Converting clear text to numerical features using TF-IDF...")
    print("Explanation: Machine learning models require numbers, not text strings. TF-IDF represents text by the importance of words across the dataset.")
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df['clean_text'])
    y = df['label'].values
    print(f"Feature matrix (X) shape: {X.shape}")
    print(f"Target vector (y) shape: {y.shape}")
    return X, y, vectorizer

def train_test_splitting(X, y):
    print("\n" + "="*40)
    print("--- Phase 7: Train-Test Split ---")
    print("Splitting dataset: 80% Training, 20% Testing (random_state=42)")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    print("\n" + "="*40)
    print("--- Phase 8 & 9: Model Training and Evaluation ---")
    
    models = {
        'Multinomial Naive Bayes': MultinomialNB(),
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # In case our test set doesn't have both classes, zero_division=0 gracefully handles it
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        results.append({
            'Model Name': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1
        })
        
        trained_models[name] = model
        
        print(f"Evaluations for {name}:")
        print(f"  Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        print("  Confusion Matrix:")
        print(cm)
        
    return pd.DataFrame(results), trained_models

def model_comparison(results_df, trained_models):
    print("\n" + "="*40)
    print("--- Phase 10: Model Comparison ---")
    print(results_df.to_string(index=False))
    
    # Select best model based on F1 Score (good metric for imbalanced data like Spam)
    best_row = results_df.loc[results_df['F1 Score'].idxmax()]
    best_model_name = best_row['Model Name']
    print(f"\nBest Model Selected: {best_model_name}")
    print(f"Explanation: We select {best_model_name} because it has the highest F1 Score ({best_row['F1 Score']:.4f}), which optimally balances precision and recall for spam detection.")
    return best_model_name, trained_models[best_model_name]

def prediction(vectorizer, model):
    print("\n" + "="*40)
    print("--- Phase 11: Prediction ---")
    print("Type an email message to check if it's Spam or Ham. (Type 'quit' to exit)")
    
    while True:
        try:
            user_input = input("\nEnter email text (or 'quit'): ")
            if user_input.strip().lower() == 'quit':
                break
            if not user_input.strip():
                continue
            
            features = vectorizer.transform([preprocess_text(user_input)])
            pred = model.predict(features)[0]
            label_map = {0: "Ham (Not Spam)", 1: "Spam"}
            print(f"--> Prediction: {label_map.get(pred, 'Unknown')}")
        except EOFError:
            break
        except KeyboardInterrupt:
            break


def save_model(vectorizer, best_model, best_model_name):
    print("\n" + "="*40)
    print("--- Phase 12: Save Model ---")
    os.makedirs('../models', exist_ok=True)
    
    model_path = '../models/best_model.pkl'
    vectorizer_path = '../models/tfidf_vectorizer.pkl'
    
    # Let's save from the root perspective assuming script is run from project root or inside src
    # To be safe, we calculate paths from __file__
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    model_file = os.path.join(models_dir, 'best_model.pkl')
    vec_file = os.path.join(models_dir, 'tfidf_vectorizer.pkl')
    
    joblib.dump(best_model, model_file)
    joblib.dump(vectorizer, vec_file)
    
    print(f"Saved best model ({best_model_name}) to: {model_file}")
    print(f"Saved TF-IDF Vectorizer to: {vec_file}")
    print("Explanation: These serialized objects can be loaded later using joblib.load() to make predictions without needing to retrain the model.")

if __name__ == "__main__":
    print("Starting Email Spam Detection Pipeline...")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'spam.csv')
    
    # Phase 2
    df = load_dataset(data_path)
    if df is not None:
        # Phase 3
        # Initially, label column name might be 'label' or 'v1'
        lbl_col = 'label' if 'label' in df.columns else ('v1' if 'v1' in df.columns else ('Category' if 'Category' in df.columns else None))
        dataset_understanding(df, lbl_col)
        
        # Phase 4
        df = data_cleaning(df)
        
        # Phase 5
        df = text_preprocessing(df)
        
        if len(df) < 5:
            print("\nDataset is too small after cleaning. Add more data to continue training.")
        else:
            # Phase 6
            X, y, vectorizer = feature_extraction(df)
            
            # Phase 7
            X_train, X_test, y_train, y_test = train_test_splitting(X, y)
            
            # Phase 8 & 9
            results_df, trained_models = train_and_evaluate_models(X_train, X_test, y_train, y_test)
            
            # Phase 10
            best_model_name, best_model = model_comparison(results_df, trained_models)
            
            # Phase 11
            prediction(vectorizer, best_model)
            
            # Phase 12
            save_model(vectorizer, best_model, best_model_name)
            
    print("\nPipeline execution complete.")
