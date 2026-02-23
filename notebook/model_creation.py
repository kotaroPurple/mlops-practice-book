
# %%
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

# %%
# Load Dataset
df_impression_log = pd.read_csv("../data/train/impression_log/impression_log.csv")
df_view_log = pd.read_csv("../data/train/view_log/view_log.csv")
df_item = pd.read_csv("../data/train/mst_item/mst_item.csv")

df_impression_log.head()
df_view_log.head()
df_item.head()

# %%
print(f"df_impression shape: {df_impression_log.shape}")
print(f"df_view_log shape: {df_view_log.shape}")
print(f"df_item shape: {df_item.shape}")

df_impression_log.info()

# %%
# Preprocesss Dataset
LOOKBACK_DAYS = 7

df_impression_log["logged_at"] = pd.to_datetime(df_impression_log["logged_at"])
df_view_log["logged_at"] = pd.to_datetime(df_view_log["logged_at"])


def get_impression_history_feature(
    df_impression_log: pd.DataFrame,
    lookback_days: int = LOOKBACK_DAYS,
) -> pd.DataFrame:
    """
    ユーザーごとのloockback_days日以内の広告表示回数を追加する。
    """
    df_impression_history = df_impression_log.merge(
        df_impression_log,
        how="left",
        on="user_id",
        suffixes=("", "_previous"),
    )

    df_impression_history["days_between_impressions"] = (
        df_impression_history["logged_at"] - df_impression_history["logged_at_previous"]
    ).dt.days

    df_impression_history = df_impression_history.query(
        f"(logged_at_previous < logged_at) and "
        f"(days_between_impressions <= {lookback_days})"
    )

    df_impression_history_feature = (
        df_impression_history.groupby("impression_id")["impression_id_previous"]
        .count()
        .reset_index(name="previous_impression_count")
    )
    return df_impression_history_feature


def get_view_history_feature(
    df_impression_log: pd.DataFrame,
    df_view_log: pd.DataFrame,
    lookback_days: int = LOOKBACK_DAYS,
) -> pd.DataFrame:
    df_view_log_drop_duplicated = df_view_log.drop_duplicates(
        subset=["user_id", "logged_at"],
        keep="last",
    )
    df_view_history = df_impression_log.merge(
        df_view_log_drop_duplicated,
        how="left",
        on="user_id",
        suffixes=("_impression", "_view"),
    )

    df_view_history["days_between_impression_and_session"] = (
        df_view_history["logged_at_impression"] - df_view_history["logged_at_view"]
    ).dt.days

    df_view_history = df_view_history.query(
        f"(logged_at_view < logged_at_impression) and "
        f"(days_between_impression_and_session <= {lookback_days})"
    )

    df_view_history_features = (
        df_view_history.groupby(
            [
                "impression_id",
            ]
        )
        .agg(
            previous_view_count=("logged_at_view", "count"),
            item_id=("item_id", "last"),
            device_type=("device_type", "last"),
        )
        .reset_index()
    )
    return df_view_history_features


def get_impression_time_feature(df_impression_log: pd.DataFrame) -> pd.DataFrame:
    df_impression_time_feature = pd.DataFrame(
        {
            "impression_id": df_impression_log["impression_id"],
            "impression_hour": df_impression_log["logged_at"].dt.hour,
            "impression_day": df_impression_log["logged_at"].dt.day,
            "impression_weekday": df_impression_log["logged_at"].dt.weekday,
        }
    )
    return df_impression_time_feature


# %%
df_impression_history_feature = get_impression_history_feature(df_impression_log)
df_view_history_feature = get_view_history_feature(df_impression_log, df_view_log)
df_impression_time_feature = get_impression_time_feature(df_impression_log)

df_train = df_impression_log.merge(df_impression_history_feature, how="left", on="impression_id")
df_train = df_train.merge(df_view_history_feature, how="left", on="impression_id")
df_train = df_train.merge(df_impression_time_feature, how="left", on="impression_id")
df_train = df_train.merge(df_item, how="left", on="item_id")

df_train["previous_impression_count"] = df_train["previous_impression_count"].fillna(0)
df_train["previous_view_count"] = df_train["previous_view_count"].fillna(-1)
df_train["impression_hour"] = df_train["impression_hour"].fillna(-1)
df_train["impression_day"] = df_train["impression_day"].fillna(-1)
df_train["impression_weekday"] = df_train["impression_weekday"].fillna(-1)
df_train["item_id"] = df_train["item_id"].fillna(-1)
df_train["device_type"] = df_train["device_type"].fillna("null")
df_train["item_price"] = df_train["item_price"].fillna(-1)
df_train["category_1"] = df_train["category_1"].fillna(-1)
df_train["category_2"] = df_train["category_2"].fillna(-1)
df_train["category_3"] = df_train["category_3"].fillna(-1)
df_train["product_type"] = df_train["product_type"].fillna(-1)

df_train["previous_impression_count"] = df_train["previous_impression_count"].astype("int")
df_train["previous_view_count"] = df_train["previous_view_count"].astype("int")
df_train["impression_hour"] = df_train["impression_hour"].astype("int")
df_train["impression_day"] = df_train["impression_day"].astype("int")
df_train["impression_weekday"] = df_train["impression_weekday"].astype("int")
df_train["item_id"] = df_train["item_id"].astype("int")
df_train["category_1"] = df_train["category_1"].astype("int")
df_train["category_2"] = df_train["category_2"].astype("int")
df_train["category_3"] = df_train["category_3"].astype("int")
df_train["product_type"] = df_train["product_type"].astype("int")

print(df_train)

# %%
feature_names = [
    "user_id",
    "app_code",
    "os_version",
    "is_4G",
    "previous_impression_count",
    "previous_view_count",
    "impression_hour",
    "impression_day",
    "impression_weekday",
    "item_id",
    "device_type",
    "item_price",
    "category_1",
    "category_2",
    "category_3",
    "product_type",
]

target = "is_click"

# Sort by impression time to split data based on the impression time
df_train = df_train.sort_values(by="logged_at")

df_train, df_test = train_test_split(df_train, test_size=0.2, random_state=42, shuffle=False)
df_train, df_valid = train_test_split(df_train, test_size=0.1, random_state=42, shuffle=False)

def preprocess(df: pd.DataFrame, hash_size: int = 2**18) -> np.ndarray:
    feature_hasher = FeatureHasher(n_features=hash_size, input_type="string")
    hashed_feature = feature_hasher.fit_transform(np.asanyarray(df.astype(str)))

    return hashed_feature

# %%
X_train_preprocessed = preprocess(df_train[feature_names])
y_train = df_train[target]

X_valid_preprocessed = preprocess(df_valid[feature_names])
y_valid = df_valid[target]

X_test_preprocessed = preprocess(df_test[feature_names])
y_test = df_test[target]


# %%
def optuna_search(X_train, y_train, X_valid, y_valid) -> tuple[float, float]:
    def objective(trial: optuna.trial._trial.Trial) -> float:
        max_alpha = 0.0001
        alpha = trial.suggest_float("alpha", 0, max_alpha)
        model = SGDClassifier(loss="log_loss", penalty="l2", random_state=42, alpha=alpha)

        model.fit(X_train, y_train)
        y_pred = model.predict_proba(X_valid)[:, 1]
        score = log_loss(y_true=y_valid, y_pred=y_pred)

        return float(score)

    print("Started Hyper Parameter (alpha) tuning.")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=10)
    best_alpha = study.best_params["alpha"]
    best_score = study.best_value
    return best_alpha, best_score


best_alpha, score = optuna_search(X_train_preprocessed, y_train, X_valid_preprocessed, y_valid)

print(f"Best alpha: {best_alpha}, score: {score}")


# %%
# Train and Evaluate
best_model = SGDClassifier(loss="log_loss", penalty="l2", random_state=42, alpha=best_alpha)
best_model.fit(X_train_preprocessed, y_train)

y_pred = best_model.predict_proba(X_test_preprocessed)[:, 1]
logloss = log_loss(y_true=y_test, y_pred=y_pred)
roc_auc = roc_auc_score(y_true=y_test, y_score=y_pred)
calibration = sum(y_pred) / sum(y_test)

print(f"test logloss: {logloss}, AUC: {roc_auc}, calibration: {calibration}")

# %%
# ROC Curve
def roc_auc_curve(y_true, y_pred):
    [fpr, tpr, thr] = roc_curve(y_true, y_pred)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label="SGDClassifier")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.show()


roc_auc_curve(y_true=y_test, y_pred=y_pred)

# %%
from sklearn.calibration import calibration_curve


def plot_calibration(y_true, y_pred, n_bins=50):
    prob_true, prob_pred = calibration_curve(y_true, y_pred, n_bins=n_bins)

    plt.figure(figsize=(6, 6))

    plt.plot([0, 0.5], [0, 0.5], "k:", label="Perfectly calibrated")
    plt.plot(prob_pred, prob_true, "s-", label="SGD Classifier")

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title("Calibration Curve")
    plt.xlim(0, 0.5)
    plt.ylim(0, 0.5)
    plt.legend(loc="best")

    plt.tight_layout()
    plt.show()


plot_calibration(y_true=y_test, y_pred=y_pred)

# %%
# Distribution of prediction value
def plot_distribution(y_true, y_pred):
    fig = plt.figure(figsize=(10, 6))
    df_hist = pd.DataFrame({"y_pred": y_pred, "is_click": y_true})
    sns.histplot(data=df_hist, x="y_pred", hue="is_click", bins=100)
    plt.title("Distribution of prediction value")
    plt.show()


plot_distribution(y_true=y_test, y_pred=y_pred)

# %%
# Calculate permutation importance
# Code reference: https://www.kaggle.com/competitions/ieee-fraud-detection/discussion/107877
def plot_permutation_importance(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    model: SGDClassifier,
    feature_names: list[str],
) -> dict[str, float]:
    df_test_perm = df_test.copy()

    permutation_importance = {}
    y_pred = model.predict_proba(X_test_preprocessed)[:, 1]
    baseline = roc_auc_score(y_test, y_pred)
    for col in feature_names:
        value = df_test[col]
        df_test_perm[col] = np.random.permutation(df_test_perm[col].values)
        X_test_perm_preprocessed = preprocess(df_test_perm[feature_names])
        y_pred = best_model.predict_proba(X_test_perm_preprocessed)[:, 1]
        permutation_importance[col] = baseline - roc_auc_score(y_test, y_pred)
        df_test_perm[col] = value

    # DataFrameに変換してソート
    df = pd.DataFrame(list(permutation_importance.items()), columns=["Feature", "Importance"])
    df = df.sort_values("Importance")

    # 棒グラフの作成
    plt.figure(figsize=(10, 6))
    plt.barh(df["Feature"], df["Importance"])
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.show()


plot_permutation_importance(df_test, y_test, best_model, feature_names)

# %%
feature_names = [
    "user_id",
    "app_code",
    "os_version",
    "is_4G",
    "previous_impression_count",
    "previous_view_count",
    "impression_hour",
    "impression_day",
    "impression_weekday",
    "item_id",
    "device_type",
    "item_price",
    "category_1",
    "category_2",
    "category_3",
    "product_type",
]

category_columns = [
    "user_id",
    "app_code",
    "os_version",
    "impression_hour",
    "impression_day",
    "impression_weekday",
    "item_id",
    "device_type",
    "category_1",
    "category_2",
    "category_3",
    "product_type",
]

for col in category_columns:
    df_train[col] = df_train[col].astype("category")
    df_valid[col] = df_valid[col].astype("category")
    df_test[col] = df_test[col].astype("category")


import lightgbm as lgb

train_data = lgb.Dataset(
    df_train[feature_names],
    label=y_train,
    # feature_name=feature_names,
    categorical_feature=category_columns,
)
valid_data = lgb.Dataset(
    df_valid[feature_names],
    label=y_valid,
    # feature_name=feature_names,
    categorical_feature=category_columns,
)

param = {"num_leaves": 31, "objective": "binary"}
param["metric"] = "auc"
num_round = 10
model = lgb.train(param, train_data, num_round, valid_sets=[valid_data])
y_pred = model.predict(df_test[feature_names])
logloss = log_loss(y_true=y_test, y_pred=y_pred)
roc_auc = roc_auc_score(y_true=y_test, y_score=y_pred)

print(f"test logloss: {logloss}, AUC: {roc_auc}")

# %%
