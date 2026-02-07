import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor



MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"
DATA_FILE = "housing.csv"



def build_pipeline(num_attribs, cat_attribs):

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])

    return full_pipeline


def load_data():
    return pd.read_csv(DATA_FILE)



def stratified_split(data):

    data["income_cat"] = pd.cut(
        data["median_income"],
        bins=[0., 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5]
    )

    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_index, _ in split.split(data, data["income_cat"]):
        strat_train_set = data.loc[train_index].drop("income_cat", axis=1)

    return strat_train_set



def train_model():

    print("Loading data...")
    housing = load_data()

    print("Performing stratified split...")
    housing = stratified_split(housing)

    housing_labels = housing["median_house_value"].copy()
    housing_features = housing.drop("median_house_value", axis=1)

    # Feature selection
    num_attribs = housing_features.drop("ocean_proximity", axis=1).columns.tolist()
    cat_attribs = ["ocean_proximity"]

    print("Building pipeline...")
    pipeline = build_pipeline(num_attribs, cat_attribs)

    print("Transforming data...")
    housing_prepared = pipeline.fit_transform(housing_features)

    print("Training Random Forest model...")
    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, housing_labels)

    print("Saving model and pipeline...")
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print("✅ Training complete and files saved!")



if __name__ == "__main__":
    train_model()
