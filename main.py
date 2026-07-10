import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.model_selection import cross_val_score

MAX_SAMPLES = 600_000
LABEL_KEY = 'Irrigation_Need'

if __name__ == '__main__':
    train = pd.read_csv('data/train.csv')[:MAX_SAMPLES].drop(columns=['id'])

    non_ordered_categorical_cols = ['Soil_Type', 'Crop_Type', 'Season', 'Irrigation_Type', 'Water_Source', 'Region']
    ordered_categorical_cols = ['Crop_Growth_Stage', 'Mulching_Used']

    numeric_cols = train.drop(
        columns=ordered_categorical_cols + non_ordered_categorical_cols + [LABEL_KEY]).columns.tolist()

    target_map = {'Low': 0, 'Medium': 1, 'High': 2}
    X_train = train.drop(columns=[LABEL_KEY])
    y_train = train[LABEL_KEY].map(target_map)

    one_hot_enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

    crop_growth_stages = ['Sowing', 'Vegetative', 'Flowering', 'Harvest']
    mulching_used = ['No', 'Yes']
    features_ordinal_enc = OrdinalEncoder(
        categories=[crop_growth_stages, mulching_used],
        handle_unknown='use_encoded_value',
        unknown_value=-1
    )

    scaler = StandardScaler()
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', scaler, numeric_cols),
            ('ord', features_ordinal_enc, ordered_categorical_cols),
            ('ohe', one_hot_enc, non_ordered_categorical_cols)
        ]
    )

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', HistGradientBoostingClassifier(class_weight='balanced', random_state=42))
    ])

    cv_accuracy = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='accuracy')
    cv_f1_macro = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='f1_macro')

    print(f"Mean Accuracy: {cv_accuracy.mean():.3f}")
    print(f"Mean Macro F1-Score: {cv_f1_macro.mean():.3f}")