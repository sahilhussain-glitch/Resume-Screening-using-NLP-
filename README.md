# Resume-Screening-using-NLP-
🔍 Automate candidate shortlisting based on resumes.
# Resume Screening using NLP

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# Sample dataset
data = pd.DataFrame({
    'resume': [
        "Python machine learning data analysis",
        "Java spring backend developer",
        "Deep learning NLP Python AI",
        "Frontend React JavaScript HTML CSS",
        "Data science statistics Python pandas",
        "Android Kotlin mobile developer"
    ],
    'category': [
        "Data Science", "Backend", "Data Science",
        "Frontend", "Data Science", "Mobile"
    ]
})

# Features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['resume'])
y = data['category']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print(classification_report(y_test, y_pred))
