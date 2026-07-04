import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, LabelEncoder

MAX_SAMPLES = 100
LABEL_KEY = 'Irrigation_Need'

if __name__ == '__main__':
    train = pd.read_csv('data/train.csv')[:MAX_SAMPLES].drop(columns=['id'])
    test = pd.read_csv('data/test.csv')[:MAX_SAMPLES]

    non_ordered_categorical_cols = ['Soil_Type', 'Crop_Type', 'Season', 'Irrigation_Type', 'Water_Source', 'Region']
    ordered_categorical_cols = ['Crop_Growth_Stage', 'Mulching_Used', 'Irrigation_Need']

    train_numerics = train.drop(columns=ordered_categorical_cols + non_ordered_categorical_cols)

    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    encoder.fit(train[non_ordered_categorical_cols])
    encoded_columns = encoder.get_feature_names_out()
    encoded_train = encoder.transform(train[non_ordered_categorical_cols])

    encoded_train = pd.DataFrame(encoded_train, columns=encoded_columns)
    encoded_train = pd.concat([train_numerics, encoded_train], axis=1)

    encoded_train = ...

    x_train = train[train.columns[:-1]]
    y_train = train[train.columns[-1]]

    model = LogisticRegression()

    model.fit(x_train, y_train)
    model.score(x_train, y_train)
    3
