
import pandas as pd

def preprocess_customer(data, scaler, encoder,
                        numeric_features, categorical_features,
                        feature_order):

    data = data.copy()

    data["TotalPages"] = (
        data["Administrative"]
        + data["Informational"]
        + data["ProductRelated"]
    )

    data["TotalDuration"] = (
        data["Administrative_Duration"]
        + data["Informational_Duration"]
        + data["ProductRelated_Duration"]
    )

    scaled = pd.DataFrame(
        scaler.transform(data[numeric_features]),
        columns=numeric_features,
        index=data.index
    )

    encoded = encoder.transform(
        data[categorical_features].astype(str)
    )

    processed = pd.concat([
        scaled,
        encoded,
        data[["Weekend"]].astype(int)
    ], axis=1)

    return processed[feature_order]
