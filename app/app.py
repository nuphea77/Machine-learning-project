
import sys
import json
import joblib
import pandas as pd
import gradio as gr
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Load saved pipeline
loaded_pipeline = joblib.load(ROOT / "models/best_model.joblib")

# Load application configuration
with open(ROOT / "app/config.json") as f:
    config = json.load(f)

raw_features = config["raw_features"]
raw_dtypes = config["raw_dtypes"]
categorical_features = config["categorical_features"]
category_choices = config["category_choices"]
examples = config["examples"]
metrics = config["metrics"]


def predict_purchase(*values):
    if len(values) != len(raw_features) or any(v is None for v in values):
        raise gr.Error("Please complete all 17 input fields.")

    input_df = pd.DataFrame([values], columns=raw_features)
    # Restore the original data types, especially the integer category codes.
    input_df = input_df.astype(raw_dtypes)

    prediction = loaded_pipeline.predict(input_df)[0]
    probability = loaded_pipeline.predict_proba(input_df)[0, 1]

    result = "Purchase" if prediction == 1 else "No Purchase"
    return result, round(float(probability) * 100, 2)

# Prediction with a short business interpretation.
def predict_with_insight(*values):
    result, probability = predict_purchase(*values)
    if result == "Purchase":
        insight = "Consider relevant product recommendations and a smooth checkout."
    else:
        insight = "Consider improving engagement with helpful content or relevant products."
    return result, probability, insight

# Group all 17 raw features.
groups = {
    "Browsing Behavior": [
        "Administrative", "Administrative_Duration",
        "Informational", "Informational_Duration",
        "ProductRelated", "ProductRelated_Duration"
    ],
    "Website Engagement": ["BounceRates", "ExitRates", "PageValues", "SpecialDay"],
    "Customer Information": [
        "Month", "VisitorType", "Weekend", "OperatingSystems", "Browser", "Region", "TrafficType"
    ]
}



# Dashboard theme
theme = gr.themes.Soft(
    primary_hue="teal",
    neutral_hue="slate"
)

css = """
.gradio-container {
    max-width: 1440px !important;
    margin: auto !important;
}
#hero {
    background: linear-gradient(120deg, #0f172a, #0f766e);
    padding: 26px 32px;
    border-radius: 20px;
    color: white;
    border: 1px solid #287e7c;
    box-shadow: 0 10px 30px #0f172a22;
}
#hero h1, #hero p {
    color: #ffffff !important;
}
#metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 12px; margin: 8px 0 16px; }
.metric { padding: 16px; border: 1px solid var(--border-color-primary); border-radius: 14px; background: var(--block-background-fill); }
.metric small { display: block; opacity: .75; font-size: 12px; }
.metric strong { display: block; font-size: 24px; margin-top: 5px; }
#scenario-note { font-size: 13px; opacity: .8; }
#predict-btn {
    min-height: 50px;
    font-size: 17px;
    border-radius: 12px;
}
"""

# Business-friendly input labels
labels = {
    "Administrative": "Administrative Pages",
    "Administrative_Duration": "Administrative Time (seconds)",
    "Informational": "Information Pages",
    "Informational_Duration": "Information Time (seconds)",
    "ProductRelated": "Product Pages Viewed",
    "ProductRelated_Duration": "Product Browsing Time (seconds)",
    "BounceRates": "Bounce Rate (0–1, e.g. 0.04 for 4%)",
    "ExitRates": "Exit Rate (0–1, e.g. 0.03 for 3%)",
    "PageValues": "Page Value (0 or above)",
    "SpecialDay": "Special Day Proximity (0–1)",
    "VisitorType": "Visitor Type",
    "OperatingSystems": "Operating System",
    "TrafficType": "Traffic Source"
}

# Visual prediction card
def dashboard_predict(*values):

    if any(value is None for value in values):
        raise gr.Error("Please complete all input fields.")

    result, probability, insight = predict_with_insight(*values)

    color = "#10b981" if result == "Purchase" else "#f59e0b"

    return f"""
    <div style="padding:24px; border:2px solid {color};
                border-radius:18px;">
        <p style="font-size:12px;letter-spacing:2px;opacity:.8;">PREDICTED CUSTOMER INTENTION</p>

        <h1 style="color:{color};">{result}</h1>

        <p>Estimated Purchase Probability</p>

        <h1 style="font-size:48px;">{probability:.2f}%</h1>

        <div style="background:#cbd5e1; border-radius:20px;
                    height:14px; overflow:hidden;">
            <div style="background:{color}; height:14px;
                        width:{probability}%;"></div>
        </div>

        <br>
        <h3>Business Recommendation</h3>
        <p>{insight}</p>
        <p style="opacity:.7;font-size:12px;">Model estimate, not a guaranteed purchase outcome.</p>
    </div>
    """

# Compatibility with Gradio versions
modern = int(gr.__version__.split(".")[0]) >= 6

style = {"theme": theme, "css": css}

components = {}

with gr.Blocks(
    **({} if modern else style)
) as dashboard:

    gr.HTML("""
    <div id="hero">
        <p style="letter-spacing:3px;">E-COMMERCE INTELLIGENCE</p>
        <h1 style="font-size:38px;">CartSense</h1>
        <p>Understand customer behavior. Predict purchase intention.</p>
        <p>Powered by Random Forest Machine Learning</p>
    </div>
    """)

    gr.HTML(f"""
    <div id="metrics">
        <div class="metric"><small>SELECTED MODEL</small><strong>Random Forest</strong></div>
        <div class="metric"><small>TEST ACCURACY</small><strong>{metrics["accuracy"]:.2%}</strong></div>
        <div class="metric"><small>TEST F1</small><strong>{metrics["f1"]:.2%}</strong></div>
        <div class="metric"><small>ROC-AUC</small><strong>{metrics["roc_auc"]:.2%}</strong></div>
    </div>
    """)

    with gr.Row():

        with gr.Column(scale=3):

            gr.Markdown("## Customer Session Profile")

            with gr.Row():
                example_one = gr.Button("Customer A · Browsing")
                example_two = gr.Button("Customer B · Purchase intent")

            gr.Markdown("Choose a sample session to load its data and view its prediction.", elem_id="scenario-note")

            for group, features in groups.items():

                with gr.Accordion(group, open=(group == "Browsing Behavior")):

                    for i in range(0, len(features), 2):

                        with gr.Row():

                            for feature in features[i:i+2]:

                                label = labels.get(feature, feature)

                                if feature in categorical_features:

                                    choices = category_choices[feature]

                                    components[feature] = gr.Dropdown(
                                        choices=choices,
                                        value=choices[0],
                                        label=label
                                    )

                                elif feature == "Weekend":

                                    components[feature] = gr.Checkbox(
                                        label=label
                                    )
                                elif feature in ["BounceRates", "ExitRates", "SpecialDay"]:

                                    components[feature] = gr.Slider(
                                        minimum=0,
                                        maximum=1,
                                        step=0.000000001 if feature in ["BounceRates", "ExitRates"] else 0.01,
                                        value=0,
                                        label=label
                                    )

                                else:

                                    components[feature] = gr.Number(
                                        label=label,
                                        value=0,
                                        minimum=0,
                                        maximum=1 if feature in ["BounceRates", "ExitRates", "SpecialDay"] else None,
                                        precision=0 if feature in ["Administrative", "Informational", "ProductRelated"] else None
                                    )

        with gr.Column(scale=2):

            gr.Markdown("## Prediction Intelligence")

            result_card = gr.HTML(
                "<p>Enter customer information and click Predict.</p>"
            )

            predict_btn = gr.Button(
                "Analyze Customer",
                variant="primary",
                elem_id="predict-btn"
            )

            ordered_inputs = [
                components[f] for f in raw_features
            ]

            gr.ClearButton(
                ordered_inputs + [result_card],
                value="Clear Form"
            )

            gr.Markdown("""
            ### About the Model

            Random Forest analyzes customer browsing
            patterns to estimate purchase intention.

            Predictions are estimates, not guarantees.
            """)

    predict_btn.click(
        fn=dashboard_predict,
        inputs=ordered_inputs,
        outputs=result_card
    )

    # Return native Python values and automatically calculate the sample result.
    def load_example(index):
        values = examples[index]
        return list(values) + [dashboard_predict(*values)]

    example_one.click(
        fn=lambda: load_example(0),
        outputs=ordered_inputs + [result_card]
    )

    example_two.click(
        fn=lambda: load_example(1),
        outputs=ordered_inputs + [result_card]
    )

    gr.Markdown(
        "---\n"
        "CartSense | Digital Business | CADT | Machine Learning Project"
    )


if __name__ == "__main__":
    dashboard.launch(
        share=False,
        show_error=True,
        **(style if modern else {})
    )
