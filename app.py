import streamlit as st
import joblib
import pandas as pd

# Page Config
st.set_page_config(page_title="Emotion Predictor", page_icon="😊", layout="centered")

# Emotion labels (order same as model training)
emotion_labels = ['sadness', 'anger', 'love', 'surprise', 'fear', 'joy']

# Emojis
emotion_emojis = {
    'sadness': '😢',
    'anger': '😡',
    'love': '❤️',
    'surprise': '😲',
    'fear': '😨',
    'joy': '😊'
}

# Background colors for emotions
emotion_colors = {
    'sadness': '#d0e1f9',
    'anger': '#ffcccc',
    'love': '#ffe0e9',
    'surprise': '#fff6d1',
    'fear': '#d6d6d6',
    'joy': '#d4fcd4'
}

# Load model and vectorizer
@st.cache_resource
def load_model():
    model = joblib.load("logistic_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_model()

# Title
st.markdown("<h1 style='text-align: center;'>🎭 Emotion Detection from Text</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Type a sentence and I'll guess the emotion — with style!</p>", unsafe_allow_html=True)

# User input
user_input = st.text_area("💬 Enter your text here:", height=150)

# Predict button
if st.button("🔍 Predict Emotion"):
    if not user_input.strip():
        st.warning("Please enter some text first.")
    else:
        # Transform and predict
        X = vectorizer.transform([user_input])
        pred_num = model.predict(X)[0]
        prediction = emotion_labels[pred_num]

        # Change background color
        bg_color = emotion_colors.get(prediction, "#FFFFFF")
        st.markdown(f"""
            <style>
                .stApp {{
                    background-color: {bg_color};
                }}
            </style>
        """, unsafe_allow_html=True)

        # Display prediction
        st.markdown(f"<h2 style='text-align:center;'>Prediction: {prediction} {emotion_emojis.get(prediction, '')}</h2>", unsafe_allow_html=True)

        # Fun effects
        if prediction == "joy":
            st.balloons()
        elif prediction == "anger":
            st.markdown("<div style='animation: shake 0.5s; animation-iteration-count: 3;'>😡</div>", unsafe_allow_html=True)
            st.markdown("""
                <style>
                    @keyframes shake {
                        0% { transform: translate(1px, 1px) rotate(0deg); }
                        10% { transform: translate(-1px, -2px) rotate(-1deg); }
                        20% { transform: translate(-3px, 0px) rotate(1deg); }
                        30% { transform: translate(3px, 2px) rotate(0deg); }
                        40% { transform: translate(1px, -1px) rotate(1deg); }
                        50% { transform: translate(-1px, 2px) rotate(-1deg); }
                        60% { transform: translate(-3px, 1px) rotate(0deg); }
                        70% { transform: translate(3px, 1px) rotate(-1deg); }
                        80% { transform: translate(-1px, -1px) rotate(1deg); }
                        90% { transform: translate(1px, 2px) rotate(0deg); }
                        100% { transform: translate(1px, -2px) rotate(-1deg); }
                    }
                </style>
            """, unsafe_allow_html=True)

        # Show probabilities as a chart
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[0]
            df = pd.DataFrame({
                "Emotion": emotion_labels,
                "Probability": proba
            }).sort_values(by="Probability", ascending=False)

            st.subheader("📊 Prediction Confidence")
            st.bar_chart(df.set_index("Emotion"))
