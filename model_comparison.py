from functools import lru_cache
import hashlib
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

DATA = Path(__file__).with_name('spacex_launch_geo.csv')


def prepare_data(data=None):
    df = pd.read_csv(DATA) if data is None else data.copy()
    df.columns = [str(c).strip() for c in df.columns]
    outcome_col = next((c for c in ['Landing Outcome', 'Outcome'] if c in df), None)
    if outcome_col:
        df[outcome_col] = df[outcome_col].astype('string').str.replace(r'\s+', ' ', regex=True).str.strip()
        outcome = df[outcome_col].str.casefold()
        attempted = outcome.str.startswith(('success', 'failure'))
        df = df.loc[attempted].copy()
        outcome = df.loc[attempted, outcome_col].str.casefold()
        y = outcome.str.startswith('success').astype(int)
    else:
        y = pd.to_numeric(df.get('class'), errors='coerce')
        keep = y.notna()
        df, y = df.loc[keep].copy(), y.loc[keep].astype(int)
    if 'Launch Site' in df:
        df['Launch Site'] = df['Launch Site'].replace({'CCAFS SLC-40': 'CCAFS LC-40'})
    if 'Booster Version' in df:
        text = df['Booster Version'].astype('string')
        df['Booster Category'] = text.str.extract(r'(?i)(v1\.0|v1\.1|FT|B4|B5)', expand=False).str.upper()
        df['Booster Category'] = df['Booster Category'].replace({'V1.0': 'v1.0', 'V1.1': 'v1.1'})
    features = [c for c in ['Payload Mass (kg)', 'Orbit', 'Launch Site', 'Booster Category'] if c in df]
    X = df[features].copy()
    if 'Payload Mass (kg)' in X:
        X['Payload Mass (kg)'] = pd.to_numeric(X['Payload Mass (kg)'], errors='coerce').replace(0, np.nan)
    return df, X, pd.Series(y, index=df.index, name='class').astype(int)


def _pipeline(X, clf):
    numeric = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X if c not in numeric]
    prep = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), numeric),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('encode', OneHotEncoder(handle_unknown='ignore'))]), categorical),
    ])
    return Pipeline([('preprocess', prep), ('model', clf)])


@lru_cache(maxsize=2)
def _evaluate(path, stamp):
    return _train(pd.read_csv(path))


def train_and_compare(data=None):
    if data is None:
        return _evaluate(str(DATA), DATA.stat().st_mtime_ns)
    frame = data.copy()
    payload = frame.to_json(orient='split', date_format='iso')
    key = hashlib.sha256(payload.encode()).hexdigest()
    return _evaluate_frame(key, payload)


@lru_cache(maxsize=2)
def _evaluate_frame(key, payload):
    return _train(pd.read_json(StringIO(payload), orient='split'))


def _train(df):
    df, X, y = prepare_data(df)
    counts = y.value_counts()
    outer_n = min(5, int(counts.min()))
    if outer_n < 2:
        raise ValueError('At least two examples per landing class are required.')
    outer = RepeatedStratifiedKFold(n_splits=outer_n, n_repeats=5, random_state=42)
    candidates = {
        'Logistic Regression': (LogisticRegression(max_iter=2000, solver="liblinear"), {'model__C': [0.1, 1, 10], 'model__class_weight': [None, 'balanced']}),
        'RBF SVM': (SVC(), {'model__C': [0.1, 1, 10], 'model__gamma': ['scale', 0.01], 'model__class_weight': [None, 'balanced']}),
        'Random Forest': (RandomForestClassifier(random_state=42), {'model__n_estimators': [200], 'model__max_features': ['sqrt', 0.8], 'model__min_samples_leaf': [1, 3], 'model__class_weight': [None, 'balanced']}),
        'Extra Trees': (ExtraTreesClassifier(random_state=42), {'model__n_estimators': [200], 'model__max_features': ['sqrt', 0.8], 'model__min_samples_leaf': [1, 3], 'model__class_weight': [None, 'balanced']}),
        'Decision Tree': (DecisionTreeClassifier(random_state=42), {'model__max_depth': [2, 4, None], 'model__min_samples_leaf': [1, 3], 'model__class_weight': [None, 'balanced']}),
        'KNN': (KNeighborsClassifier(), {'model__n_neighbors': [3, 5], 'model__weights': ['uniform', 'distance']}),
    }
    rows, cms = [], {}
    for name, (clf, params) in candidates.items():
        fold = []
        truth, preds = [], []
        for tr, te in outer.split(X, y):
            Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
            inner_n = min(3, int(ytr.value_counts().min()))
            model = _pipeline(X, clf)
            search = GridSearchCV(model, params, cv=StratifiedKFold(n_splits=inner_n, shuffle=True, random_state=42), scoring='f1', n_jobs=1)
            search.fit(Xtr, ytr)
            pred = search.predict(Xte)
            fold.append((accuracy_score(yte, pred), f1_score(yte, pred, zero_division=0), balanced_accuracy_score(yte, pred), precision_score(yte, pred, zero_division=0), recall_score(yte, pred, zero_division=0)))
            truth.extend(yte.tolist()); preds.extend(pred.tolist())
        a = np.asarray(fold)
        rows.append({'Model': name, **{metric: float(a[:, i].mean()) for i, metric in enumerate(['Accuracy', 'F1', 'Balanced accuracy', 'Precision', 'Recall'])}, **{metric + ' SD': float(a[:, i].std(ddof=1)) for i, metric in enumerate(['Accuracy', 'F1', 'Balanced accuracy', 'Precision', 'Recall'])}})
        cms[name] = confusion_matrix(truth, preds, labels=[0, 1])
    majority = int(y.mean() >= .5)
    baseline = {'Model': 'Majority baseline', 'Accuracy': float(accuracy_score(y, np.full(len(y), majority))), 'F1': float(f1_score(y, np.full(len(y), majority), zero_division=0)), 'Balanced accuracy': .5, 'Precision': 0.0 if majority == 0 else float(y.mean()), 'Recall': 0.0 if majority == 0 else 1.0}
    rows.append(baseline)
    result = pd.DataFrame(rows).sort_values(['F1', 'Recall'], ascending=False)
    best = result.iloc[0]['Model']
    best_cm = cms.get(best, confusion_matrix(y, np.full(len(y), majority), labels=[0, 1]))
    dates = pd.to_datetime(df['Date'], errors='coerce') if 'Date' in df else None
    temporal = None
    if dates is not None and dates.notna().all():
        order = np.argsort(dates.to_numpy())
        cut = max(1, int(len(order) * .8))
        tr, te = order[:cut], order[cut:]
        if len(te) and y.iloc[tr].nunique() == 2:
            pipe = _pipeline(X, LogisticRegression(max_iter=2000, solver='liblinear', class_weight='balanced'))
            pipe.fit(X.iloc[tr], y.iloc[tr]); pred = pipe.predict(X.iloc[te])
            temporal = {'Accuracy': float(accuracy_score(y.iloc[te], pred)), 'F1': float(f1_score(y.iloc[te], pred, zero_division=0)), 'n_test': len(te)}
    return result, best, best_cm, len(y), int(y.sum()), temporal
