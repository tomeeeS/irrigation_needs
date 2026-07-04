import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.model_selection import cross_val_score

MAX_SAMPLES = 600_000
LABEL_KEY = 'Irrigation_Need'

if __name__ == '__main__':
    train = pd.read_csv('data/train.csv')[:MAX_SAMPLES].drop(columns=['id'])
    test = pd.read_csv('data/test.csv')[:MAX_SAMPLES]

    non_ordered_categorical_cols = ['Soil_Type', 'Crop_Type', 'Season', 'Irrigation_Type', 'Water_Source', 'Region']
    ordered_categorical_cols = ['Crop_Growth_Stage', 'Mulching_Used']

    numeric_cols = train.drop(
        columns=ordered_categorical_cols + non_ordered_categorical_cols + [LABEL_KEY]).columns.tolist()

    one_hot_enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

    crop_growth_stages = ['Sowing', 'Vegetative', 'Flowering', 'Harvest']
    mulching_used = ['No', 'Yes']
    features_ordinal_enc = OrdinalEncoder(
        categories=[crop_growth_stages, mulching_used],
        handle_unknown='use_encoded_value',
        unknown_value=-1
    )

    irrigation_need = ['Low', 'Medium', 'High']
    target_ordinal_enc = OrdinalEncoder(
        categories=[irrigation_need],
        handle_unknown='use_encoded_value',
        unknown_value=-1
    )

    X_train = train.drop(columns=[LABEL_KEY])
    y_train = target_ordinal_enc.fit_transform(train[[LABEL_KEY]]).ravel()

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
        ('classifier', LogisticRegression())
    ])

    pipeline.fit(X_train, y_train)
    print("Pipeline successfully fitted!")

    # Run 5-fold cross-validation across your pipeline
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5)

    print(f"All CV Scores: {cv_scores}")
    print(f"Real Average Performance: {cv_scores.mean():.2f}")
