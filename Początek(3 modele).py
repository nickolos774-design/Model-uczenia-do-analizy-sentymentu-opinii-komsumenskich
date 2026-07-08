import pandas as pda
import numpy as npy
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as san
import matplotlib.pyplot as pt
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier



def read_with_progress(path, name):
    ReadFile = pda.read_csv(path, sep="\t", encoding="utf-8")
    print(f"{name} gotowy: {ReadFile.shape[0]} wierszy\n")
    return ReadFile


train = read_with_progress("train.csv", "train")
test = read_with_progress("test.csv", "test")
test_features = read_with_progress("test_features.csv", "test_features")



def map_sentiment(rating):
    if rating in [1, 2]:
        return "negative"
    elif rating in [3, 4]:
        return "neutral"
    else:
        return "positive"


train['sentiment'] = train['rating'].apply(map_sentiment)
test['sentiment'] = test['rating'].apply(map_sentiment)



train = train.dropna(subset=['text', 'rating'])
test = test.dropna(subset=['text', 'rating'])


def simple_preprocess(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


train['clean_text'] = train['text'].apply(simple_preprocess)
test['clean_text'] = test['text'].apply(simple_preprocess)
test_features['clean_text'] = test_features['text'].apply(simple_preprocess)

train = train[train['clean_text'] != ""]
test = test[test['clean_text'] != ""]
test_features = test_features[test_features['clean_text'] != ""]


stop_words_pl = [
    'i', 'oraz', 'ale', 'to', 'jest', 'ja', 'ty', 'on', 'ona', 'ono',
    'my', 'wy', 'oni', 'one', 'na', 'w', 'z', 'że', 'dla', 'do', 'po',
    'pieniędzy'
]


vectorizer = TfidfVectorizer(max_features=10000, stop_words=stop_words_pl)
X_train = vectorizer.fit_transform(train['clean_text'])
X_test = vectorizer.transform(test['clean_text'])
X_test_features = vectorizer.transform(test_features['clean_text'])

y_train = train['sentiment']
y_test = test['sentiment']


print("Rozkład klas przed undersampling:")
print(Counter(y_train))

UnderS = RandomUnderSampler(random_state=0)
X_train_res, y_train_res = UnderS.fit_resample(X_train, y_train)

print("\nRozkład klas po undersampling:")
print(Counter(y_train_res))



models = {
    "Logistic Regression": LogisticRegression(max_iter=3000, class_weight='balanced'),
    "SVM": SVC(kernel='linear', probability=True, class_weight='balanced'),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=0)
}


y_preds = {}
trained_models = {}

for name, model in models.items():
    model.fit(X_train_res, y_train_res)
    y_pred = model.predict(X_test)

    y_preds[name] = y_pred
    trained_models[name] = model


results = {}

for name, preds in y_preds.items():
    print(f"\n{name}")

    acc = accuracy_score(y_test, preds) * 100
    print(f"Accuracy: {acc:.2f}%")

    report = classification_report(y_test, preds, zero_division=0, output_dict=True)
    report_tabel = pda.DataFrame(report).transpose()

    results[name] = {
        "model": trained_models[name],  
        "f1_macro": report["macro avg"]["f1-score"],
        "accuracy": accuracy_score(y_test, preds)
    }

    for col in ['precision', 'recall', 'f1-score']:
        report_tabel[col] *= 100

    print("\nClassification Report (%):")
    print(report_tabel.round(2))

    cm = confusion_matrix(y_test, preds, labels=["negative", "neutral", "positive"])
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, None] * 100

    labels = npy.array([
        [f"{cm[i,j]}\n({cm_percent[i,j]:.1f}%)" for j in range(cm.shape[1])]
        for i in range(cm.shape[0])
    ])

    san.heatmap(
        cm,
        annot=labels,
        fmt="",
        xticklabels=["negative","neutral","positive"],
        yticklabels=["negative","neutral","positive"],
        cmap="Blues"
    )

    pt.title(f"Confusion Matrix - {name}")
    pt.xlabel("Predicted")
    pt.ylabel("Actual")
    pt.show()


best_model_name = max(results, key=lambda x: results[x]["f1_macro"])
best_model = results[best_model_name]["model"]

print("\nNajlepszy model:")
print(best_model_name)



model_names = list(results.keys())
accuracies = [results[m]["accuracy"] * 100 for m in model_names]
f1_scores = [results[m]["f1_macro"] * 100 for m in model_names]

x = npy.arange(len(model_names))
width = 0.35

pt.figure()
pt.bar(x - width/2, accuracies, width, label='Accuracy')
pt.bar(x + width/2, f1_scores, width, label='F1-macro')

pt.xticks(x, model_names)
pt.ylabel("Wartość (%)")
pt.title("Porównanie modeli")
pt.legend()

for i in range(len(model_names)):
    pt.text(x[i] - width/2, accuracies[i] + 1, f"{accuracies[i]:.1f}%", ha='center')
    pt.text(x[i] + width/2, f1_scores[i] + 1, f"{f1_scores[i]:.1f}%", ha='center')

pt.show()


feature_names = npy.array(vectorizer.get_feature_names_out())
model = best_model 

coefs = model.coef_
classes = model.classes_

top_n = 10

for i, class_label in enumerate(classes):
    print(f"\n===== KLASA: {class_label.upper()} =====")

    top_idx = npy.argsort(coefs[i])[-top_n:]
    top_words = feature_names[top_idx]

    print("Top słowa:")
    for word in reversed(top_words):
        print(f"- {word}")


print("\nTworzenie predykcji dla test_features...")

test_preds = best_model.predict(X_test_features)
test_features['predicted_sentiment'] = test_preds

print("\nPodgląd wyników:")
print(test_features[['text', 'predicted_sentiment']].head())

output_file = "predictions.csv"
test_features[['text','predicted_sentiment']].to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"\nWyniki zapisane do pliku: {output_file}")