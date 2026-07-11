# Email Spam Detection Using Machine Learning

## Project Description
A complete, end-to-end Machine Learning project in Python built in VS Code. It classifies emails as **Spam** or **Ham (Not Spam)** based on their text content using a historical CSV dataset. 

## Objective
Develop a robust machine learning classification model using modern Python libraries, incorporating data cleaning, text preprocessing, model training, evaluation, capability testing, and model serialization.

## Technologies Used
- **Language**: Python 3
- **IDE**: VS Code
- **Libraries**: pandas, numpy, matplotlib, seaborn, scikit-learn, nltk, joblib

## Folder Structure
```
Email-Spam-Detection/
│
├── data/
│   └── spam.csv                # Dataset file
├── models/
│   ├── best_model.pkl          # Saved trained model
│   └── tfidf_vectorizer.pkl    # Saved TF-IDF Vectorizer
├── outputs/                    # Output logs or visualizations
├── src/
│   └── main.py                 # Core application code
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── .gitignore                  # Ignored files/folders
```

## Installation Steps
1. Make sure Python 3.x is installed.
2. Clone or open the repository in VS Code.
3. Install dependencies using:
   ```bash
   pip install -r requirements.txt
   ```
4. Place your dataset (`spam.csv`) in the `data/` directory.
5. Make sure NLTK dependencies are downloaded (the code or environment setup handles this, but they include `punkt` and `stopwords`).
6. Run the project:
   ```bash
   python src/main.py
   ```

## Workflow
1. **Load Dataset:** Reads the dataset using `pandas`.
2. **Dataset Understanding:** Summarizes data structure, data types, and missing values.
3. **Data Cleaning:** Removes duplicate and unnecessary columns, drops NaN values, standardizes column names to `label` and `text`.
4. **Text Preprocessing:** Prepares raw email text for tokenization.
5. **Feature Extraction:** Converts cleaned text into numerical format using TF-IDF.
6. **Train-Test Split:** Divides data 80/20.
7. **Model Training:** Trains four distinct algorithms (Naive Bayes, Logistic Regression, Decision Tree, Random Forest).
8. **Model Evaluation:** Assesses performance using standard metrics.
9. **Model Comparison:** Identifies the best-performing model based on the F1 Score.
10. **Prediction:** Allows testing on new custom email strings.
11. **Save Model:** Serializes the best model and vectorizer with Joblib.

## Text Preprocessing Pipeline
- **Lowercase Conversion:** Unifying text case ensures "Hello" and "hello" reflect the same word.
- **Punctuation & Number Removal:** Strips away non-alphabetical characters that hold little context.
- **Tokenization:** Splits long strings into lists of words (tokens).
- **Stopword Removal:** Eliminates highly common words like "the", "a", "is" from the NLTK stopword list.
- **Stemming:** Returns words to their linguistic root (e.g., "running" becomes "run") using PorterStemmer to reduce duplication.

## Machine Learning Models Used
- Multinomial Naive Bayes
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

## Evaluation Metrics
- **Accuracy:** The percentage of correctly classified instances.
- **Precision:** The proportion of predicted Spam emails that are actually Spam.
- **Recall:** Out of all actual Spam emails, how many were correctly caught.
- **F1 Score:** The harmonic mean between Precision and Recall. Essential for imbalanced datasets like Spam detection.
- **Confusion Matrix:** Provides a table visualizing True Positives, True Negatives, False Positives, and False Negatives.

## Results
The program trains the models, automatically selects the best classifier based on F1 Score, and saves the final selection to the **models** folder. 

## Future Improvements
- Test with more advanced NLP embeddings (like Word2Vec, GloVe, or BERT).
- Fine-tune hyperparameters for Random Forest and Logistic Regression.
- Add an interactive Web API using FastAPI or Flask to interact with the model remotely.
