import os
import sys
import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "snake_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "snake_ai_model.pkl")

FEATURE_COLS = [
    "dist_front",
    "dist_right",
    "dist_left",
    "dist_front_right",
    "dist_front_left",
    "danger_front",
    "danger_right",
    "danger_left",
    "food_rel_front",
    "food_rel_right",
    "snake_len_norm",
]
TARGET_COL = "action"
ACTION_NAMES = {0: "أمام (0)", 1: "يمين (1)", 2: "يسار (2)"}


def load_and_clean_data():
    if not os.path.isfile(DATA_PATH):
        print(f"[خطأ] لم يتم العثور على الملف: {DATA_PATH}")
        print("العب بضع جولات في snake.py أولاً ليتم إنشاء ملف البيانات.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH).dropna()
    total_rows = len(df)
    total_games = df["game_id"].nunique()

    print("=" * 55)
    print(f"إجمالي الصفوف المسجلة : {total_rows}")
    print(f"عدد الجولات المسجلة   : {total_games}")
    print(f"أعلى نتيجة (Score)    : {df['final_score'].max()}")
    print(f"متوسط نتيجة الجولات   : {df.groupby('game_id')['final_score'].first().mean():.2f}")

    if total_rows < 50:
        print("\n[تنبيه] البيانات قليلة جداً للتدريب (أقل من 50 صفاً). العب بضع جولات إضافية ثم أعد المحاولة.")
        sys.exit(1)

    # فلترة الجولات الضعيفة تلقائياً إذا توفر عدد كافٍ من البيانات
    if total_rows >= 600 and df["final_score"].nunique() > 1:
        score_threshold = max(3, int(df["final_score"].quantile(0.25)))
        filtered = df[df["final_score"] >= score_threshold]
        if len(filtered) >= 400 and filtered[TARGET_COL].nunique() == df[TARGET_COL].nunique():
            removed = total_rows - len(filtered)
            df = filtered.reset_index(drop=True)
            print(f"تمت فلترة الجولات الأقل من {score_threshold} نقاط (استبعاد {removed} صف ضعيف).")

    print("\nتوزيع قراراتك في البيانات المستخدمة للتدريب:")
    counts = df[TARGET_COL].value_counts().sort_index()
    for act, cnt in counts.items():
        pct = (cnt / len(df)) * 100
        print(f"  - {ACTION_NAMES.get(act, act)}: {cnt} صف ({pct:.1f}%)")
    print("=" * 55)

    return df


def split_dataset(df):
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].astype(int).values
    groups = df["game_id"].values

    # تقسيم حسب رقم الجولة لمنع تسرب خطوات متتالية من نفس الجولة بين التدريب والاختبار
    if df["game_id"].nunique() >= 4:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(X, y, groups))
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        if len(set(y_train)) == len(set(y)):
            return X_train, X_test, y_train, y_test

    # خطة بديلة إذا كان عدد الجولات قليلاً
    stratify = y if pd.Series(y).value_counts().min() >= 2 else None
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)


def train_and_evaluate():
    df = load_and_clean_data()
    X_train, X_test, y_train, y_test = split_dataset(df)

    # مقارنة 3 نماذج مختلفة واختيار الأفضل تلقائياً بناءً على Macro F1
    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=250,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=250,
            max_depth=16,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "NeuralNet (MLP)": Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=350,
                random_state=42,
            )),
        ]),
    }

    best_name = None
    best_model = None
    best_f1 = -1.0
    best_preds = None

    print("\nجاري تدريب ومقارنة النماذج...\n")
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
        print(f"  * {name:<16} | الدقة (Accuracy): {acc * 100:5.2f}% | التوازن (Macro F1): {macro_f1 * 100:5.2f}%")

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_name = name
            best_model = model
            best_preds = preds

    print("\n" + "=" * 55)
    print(f"النموذج الفائز: {best_name} (Macro F1 = {best_f1 * 100:.2f}%)")
    print("=" * 55)

    present_labels = sorted(list(set(y_test) | set(best_preds)))
    label_names = [ACTION_NAMES.get(i, str(i)) for i in present_labels]
    print("\nتقرير الأداء لكل حركة:")
    print(classification_report(y_test, best_preds, labels=present_labels, target_names=label_names, zero_division=0))

    print("مصفوفة الالتباس (الصفوف = قرارك الحقيقي، الأعمدة = توقع النموذج):")
    print(confusion_matrix(y_test, best_preds, labels=present_labels))

    # عرض أهم الخصائص التي اعتمد عليها النموذج إن كانت متاحة
    if hasattr(best_model, "feature_importances_"):
        importances = sorted(
            zip(FEATURE_COLS, best_model.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
        print("\nأكثر 5 خصائص أثّرت في قرارات النموذج:")
        for feat, imp in importances[:5]:
            print(f"  - {feat:<18}: {imp * 100:.1f}%")

    # حفظ النموذج الجاهز للتشغيل داخل اللعبة
    payload = {
        "model": best_model,
        "model_name": best_name,
        "features": FEATURE_COLS,
    }
    joblib.dump(payload, MODEL_PATH)
    print(f"\n[تم الحفظ بنجاح] ملف النموذج جاهز في: {MODEL_PATH}")


if __name__ == "__main__":
    train_and_evaluate()