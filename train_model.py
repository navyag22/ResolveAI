"""ResolveAI: classify Product from Issue and Sub-issue.

Run from the project root:
    python train_model.py

Requires: pandas, scikit-learn, joblib
"""
# -----------------------------------------------------------------------
# 1. REFERENCES
# -----------------------------------------------------------------------

from pathlib import Path
import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

# ---------------------------------------------------------------
# 2. VARIABLES
# ----------------------------------------------------------------
DATA_PATH = Path('Data/Raw/Source270926.csv')
MODEL_PATH = Path('Models/model1.pkl')
RANDOM_STATE = 42
# Balance TRAINING records only. Avoid dropping rare categories.
TRAIN_SAMPLES_PER_CLASS = 2000

# All 11 Product values verified against the uploaded CSV.
CATEGORY_MAPPING = {
    'Credit reporting or other personal consumer reports': 'Credit Reporting',
    'Debt collection': 'Debt Collection',
    'Credit card': 'Credit Card',
    'Checking or savings account': 'Bank Account',
    'Vehicle loan or lease': 'Vehicle Loan',
    'Money transfer, virtual currency, or money service': 'Money Transfer',
    'Payday loan, title loan, personal loan, or advance loan': 'Personal / Payday Loan',
    'Student loan': 'Student Loan',
    'Mortgage': 'Mortgage',
    'Prepaid card': 'Prepaid Card',
    'Debt or credit management': 'Debt / Credit Management',
}

# -------------------------------------------------------------------------
# 3. SUPPORT FUNCTION FOR INDEPENDENT FEATURE GENERATION(x)
# --------------------------------------------------------------------------
def make_text(frame: pd.DataFrame) -> pd.Series:
    """Use both structured issue fields as one text feature."""
    issue = frame['Issue'].fillna('').astype(str).str.strip()
    sub_issue = frame['Sub-issue'].fillna('').astype(str).str.strip()
    return 'Issue: ' + issue + ' | Sub-issue: ' + sub_issue

# --------------------------------------------------
# 4. SUPPORT FUNCTION FOR CLASS BALANCE USING SMOTE
# --------------------------------------------------

def balance_training_data(X_train: pd.Series, y_train: pd.Series):

    """
    Balance training data using SMOTE.

    Steps:
    1. Convert complaint text into TF-IDF features.
    2. Identify minority classes.
    3. Generate synthetic samples using SMOTE.
    4. Return balanced numerical features and labels.
    """

    # Step 1: Convert text into numerical features
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        ngram_range=(1, 2)
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)

    # Step 2: Determine the smallest class size
    min_class_size = y_train.value_counts().min()

    if min_class_size < 2:
        raise ValueError(
            "SMOTE requires at least 2 training samples per class."
        )

    sampling_strategy = {
        category: TRAIN_SAMPLES_PER_CLASS
        for category, count in y_train.value_counts().items()
        if count < TRAIN_SAMPLES_PER_CLASS
    }
    # Step 3: Configure SMOTE
    smote = SMOTE(
        sampling_strategy=sampling_strategy,
        random_state=RANDOM_STATE,
        k_neighbors=min(5, min_class_size - 1)
    )

    # Step 4: Apply SMOTE to training data
    X_train_balanced, y_train_balanced = smote.fit_resample(
        X_train_tfidf,
        y_train
    )

    print("\nClass distribution BEFORE SMOTE:")
    print(y_train.value_counts())

    print("\nClass distribution AFTER SMOTE:")
    print(pd.Series(y_train_balanced).value_counts())

    return X_train_balanced, y_train_balanced, vectorizer

# --------------------------------------------------------------------------------
# 5. MAIN FUNCTION
# --------------------------------------------------------------------------------

def main():
    print('Loading:', DATA_PATH)
    df = pd.read_csv(DATA_PATH, usecols=['Issue', 'Sub-issue', 'Product'], low_memory=False)
    print('Original records:', len(df))
    print('\nOriginal Product counts:\n', df['Product'].value_counts().to_string())

    # Fail loudly if the data source introduces previously unseen labels.
    unknown = sorted(set(df['Product'].dropna().unique()) - set(CATEGORY_MAPPING))
    if unknown:
        raise ValueError(f'Unmapped Product values: {unknown}')

    df = df.dropna(subset=['Product', 'Issue']).copy()
    df['Category'] = df['Product'].map(CATEGORY_MAPPING)
    df['Text'] = make_text(df)
    df = df[df['Issue'].astype(str).str.strip().ne('')]
    # DO NOT drop duplicate Issues: different Sub-issues and Products may share the same Issue.
    # Duplicate rows are retained for frequency analysis; splitting identical pairs across
    # train/test can make test results optimistic. See note in accompanying answer.
    df.head()
    x = df["Text"]
    y = df["Category"]

    # Split the dataset before applying SMOTE
    X_train, X_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print('\nTraining distribution BEFORE balancing:')
    print(y_train.value_counts().to_string())

    # Apply SMOTE only once
    X_train_balanced, y_train_balanced, vectorizer = balance_training_data(
        X_train,
        y_train
    )

    print('\nTraining distribution AFTER balancing:')
    print(y_train_balanced.value_counts().to_string())

    print('\nTest distribution (unchanged):')
    print(y_test.value_counts().to_string())

    print('\nTraining model...')

    # Create Logistic Regression classifier
    model = LogisticRegression(
        max_iter=2000,
        class_weight=None,
        random_state=RANDOM_STATE
    )

    # Train using SMOTE-balanced TF-IDF features
    model.fit(X_train_balanced, y_train_balanced)

    # Convert test data using the SAME fitted vectorizer
    X_test_tfidf = vectorizer.transform(X_test)

    # Predict product categories
    predictions = model.predict(X_test_tfidf)

    # --------------------------------------------------
    # 7. MODEL EVALUATION
    # --------------------------------------------------

    print(f'\nAccuracy: {accuracy_score(y_test, predictions):.4f}')

    print(
        f'Macro F1: '
        f'{f1_score(y_test, predictions, average="macro", zero_division=0):.4f}'
    )

    print(
        '\nClassification report:\n',
        classification_report(y_test, predictions, zero_division=0)
    )

    print(
        '\nConfusion matrix (model.classes_ order):\n',
        list(model.classes_)
    )

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=model.classes_
        )
    )

    # --------------------------------------------------
    # 8. SAVE TRAINED MODEL AND VECTORIZER
    # --------------------------------------------------
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save model and vectorizer together
    joblib.dump(
        {
            "model": model,
            "vectorizer": vectorizer
        },
        MODEL_PATH
    )

    print('\nSaved model:', MODEL_PATH)

    # --------------------------------------------------
    # 9. TEST PREDICTION
    # --------------------------------------------------

    print('\nPrediction example:')

    example = make_text(
        pd.DataFrame([{
            'Issue': 'Incorrect information on your report',
            'Sub-issue': 'Account status incorrect'
        }])
    )

    # Convert example into TF-IDF features
    example_tfidf = vectorizer.transform(example)

    # Predict category
    prediction = model.predict(example_tfidf)

    print('Predicted Category:', prediction[0])


if __name__ == '__main__':
    main()
