import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from textblob import TextBlob

# Custom module imports
from data_generator import generate_synthetic_data
from model_pipeline import FeedbackModelPipeline, download_nltk

# Set the wide layout config for Streamlit
st.set_page_config(page_title="Learning Difficulty Detector", page_icon="📚", layout="wide")

# Use Streamlit's caching to avoid continuous downloads
@st.cache_resource
def setup_nltk():
    download_nltk()

setup_nltk()

# Cache generated data
@st.cache_data
def load_data(num_samples=10000):
    return generate_synthetic_data(num_samples)

# Helper function rendering WordCloud given a Series of texts
def plot_wordcloud(text_series, title):
    text = " ".join(text_series.dropna())
    # Generate wordcloud
    wordcloud = WordCloud(width=800, height=400, background_color='white', colormap='viridis').generate(text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(title, fontsize=16)
    return fig

# Initialize Session State Variables
if 'data' not in st.session_state:
    st.session_state['data'] = None
if 'pipeline' not in st.session_state:
    st.session_state['pipeline'] = FeedbackModelPipeline()
if 'results' not in st.session_state:
    st.session_state['results'] = None
if 'labels' not in st.session_state:
    st.session_state['labels'] = None

# Sidebar Content
st.sidebar.title("📚 NLP & MLOps Dashboard")
st.sidebar.markdown("Navigate through the ML lifecycle steps.")
page = st.sidebar.radio("Navigation Menu", [
    "1. Data Generation & EDA", 
    "2. Model Training", 
    "3. Evaluation Metrics", 
    "4. Prediction App (Deployment)"
])

# Page 1: Data Generation
if page == "1. Data Generation & EDA":
    st.title("📊 Step 1: Synthetic Data Generation & EDA")
    st.markdown("""
    Welcome to the **Learning Difficulty Detector**!  
    Real-world student feedback is often hard to gather due to privacy. Here, we generate a synthetic 
    dataset using natural language patterns infused with **noise** (like typos), mimicking real-world feedback.
    """)
    
    # User Input
    num_samples = st.sidebar.slider("Number of synthetic samples to generate", 1000, 20000, 10000)
    
    if st.button("Generate Dataset", type="primary"):
        with st.spinner(f"Generating {num_samples} feedback records..."):
            df = load_data(num_samples)
            # Add Sentiment Score for Advanced Feature (Feature engineering)
            df['sentiment'] = df['feedback_text'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)
            st.session_state['data'] = df
            st.success("Successfully generated dataset!")
            
    if st.session_state['data'] is not None:
        df = st.session_state['data']
        
        st.divider()
        st.subheader("Raw Data Sample")
        st.dataframe(df.head(10), use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Class Distribution")
            fig, ax = plt.subplots()
            sns.countplot(data=df, y='difficulty_label', order=df['difficulty_label'].value_counts().index, ax=ax, palette='Set2')
            ax.set_xlabel('Count')
            ax.set_ylabel('Difficulty Categories')
            st.pyplot(fig)
            
        with col2:
            st.subheader("Sentiment Distribution by Category")
            fig2, ax2 = plt.subplots()
            sns.boxplot(data=df, x='sentiment', y='difficulty_label', ax=ax2, palette='pastel')
            ax2.set_xlabel('Sentiment Score (-1.0 to 1.0)')
            ax2.set_ylabel('')
            st.pyplot(fig2)
        
        st.divider()
        st.subheader("Word Cloud for Common Issues")
        st.markdown("Identify the most common words uniquely associated with each difficulty label category.")
        selected_category = st.selectbox("Select Category for Word Cloud analysis:", df['difficulty_label'].unique())
        
        cat_text = df[df['difficulty_label'] == selected_category]['feedback_text']
        st.pyplot(plot_wordcloud(cat_text, f"Term Frequencies: {selected_category}"))

# Page 2: Model Training
elif page == "2. Model Training":
    st.title("🧠 Step 2: NLP Model Training")
    st.markdown("""
    Here, the raw text is preprocessed (lowercased -> punctuation removed -> tokenized -> **lemmatized**) 
    and feature extraction is performed using **TF-IDF Vectorizer**.
    
    We train multiple baseline classifiers:
    1. **Logistic Regression**
    2. **Naive Bayes (Multinomial)**
    3. **Random Forest Classifier**
    """)
    
    if st.session_state['data'] is None:
        st.warning("⚠️ Please generate the synthetic dataset in Step 1 first.")
    else:
        if st.button("Start Machine Learning Pipeline", type="primary"):
            with st.spinner("Extracting TF-IDF Features and Training Models... This might take a minute."):
                pipeline = st.session_state['pipeline']
                
                # Split the data
                (X_train, X_test, y_train, y_test), labels = pipeline.prepare_data(st.session_state['data'])
                st.session_state['labels'] = labels
                
                # Train Models and Calculate Metrics
                results = pipeline.train_and_evaluate(X_train, X_test, y_train, y_test)
                st.session_state['results'] = results
                
                # Persistence
                pipeline.save_model("best_model.pkl", "vectorizer.pkl")
                
                st.success(f"Training Complete! The **{pipeline.best_model_name}** achieved the highest F1-score and was saved to disk.")
                
        elif st.session_state['results'] is not None:
            st.info("Models are already trained and ready! Proceed to Step 3 for Evaluation Metrics or Step 4 to Deploy.")

# Page 3: Evaluation Metrics
elif page == "3. Evaluation Metrics":
    st.title("📈 Step 3: Model Evaluation")
    
    if st.session_state['results'] is None:
        st.warning("⚠️ Please train models in Step 2 to view their evaluation metrics.")
    else:
        results = st.session_state['results']
        
        st.markdown("### Model Comparison Matrix")
        st.markdown("We evaluate performance based on Accuracy, Precision, Recall, and the **F1-Score** (to handle any slight imbalances).")
        
        comparison = []
        for name, metrics in results.items():
            comparison.append({
                "Model": name,
                "Accuracy": metrics['accuracy'],
                "Precision": metrics['precision'],
                "Recall": metrics['recall'],
                "F1 Score": metrics['f1_score']
            })
            
        comp_df = pd.DataFrame(comparison).set_index('Model')
        # Display nicely styled DataFrame
        st.dataframe(comp_df.style.highlight_max(axis=0, color='lightgreen'), use_container_width=True)
        
        st.divider()
        st.markdown("### F1-Scores Visualization")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(x=comp_df.index, y=comp_df['F1 Score'], palette='viridis', ax=ax)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel('F1 Score')
        for i, val in enumerate(comp_df['F1 Score']):
            ax.text(i, val + 0.02, f'{val:.3f}', ha='center')
        st.pyplot(fig)
        
        st.divider()
        st.markdown("### Test Dataset Confusion Matrices")
        st.markdown("Below are the confusion matrices analyzing what classes our models get wrong/right.")
        
        cols = st.columns(3)
        for idx, (name, metrics) in enumerate(results.items()):
            with cols[idx]:
                st.markdown(f"**{name}**")
                fig_cm, ax_cm = plt.subplots(figsize=(4, 4))
                sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax_cm)
                ax_cm.set_xlabel('Predicted')
                ax_cm.set_ylabel('Actual')
                st.pyplot(fig_cm)
                
        # Detailed Classification Report of the best model
        st.divider()
        pipeline = st.session_state['pipeline']
        best_name = pipeline.best_model_name
        st.markdown(f"### Detailed Classification Report: {best_name} (Winning Model)")
        
        clf_dict = results[best_name]['classification_report']
        clf_df = pd.DataFrame(clf_dict).transpose()
        st.dataframe(clf_df.style.background_gradient(cmap='Blues'), use_container_width=True)

# Page 4: Prediction / Inference
elif page == "4. Prediction App (Deployment)":
    st.title("🎯 Step 4: Live Prediction (Deployment Stage)")
    st.markdown("""
    Use the best performing pre-trained model to classify learning difficulties from unseen feedback text. 
    This is what the final deployed application function looks like.
    """)
    
    # Load Model if Session state empty
    pipeline = st.session_state['pipeline']
    
    if st.session_state['results'] is None:
        if os.path.exists("best_model.pkl") and os.path.exists("vectorizer.pkl"):
            try:
                pipeline.load_model()
                st.success("Loaded pre-trained model and vectorizer from disk!")
            except Exception as e:
                st.error(f"Failed to load model: {e}")
                st.stop()
        else:
            st.warning("⚠️ No trained framework found. Please train models in Step 2 first.")
            st.stop()
            
    st.divider()
    st.markdown("### Enter Student Feedback")
    user_input = st.text_area("Feedback Text", placeholder="Example: The pointers concept in C was confusing and the pace was too fast.")
    
    if st.button("Predict Learning Difficulty", type="primary"):
        if user_input.strip() == "":
            st.error("Text cannot be empty. Please enter feedback.")
        else:
            # Inference prediction
            prediction = pipeline.predict(user_input)
            
            # Additional feature: Sentiment Analysis
            sentiment_score = TextBlob(user_input).sentiment.polarity
            
            st.markdown("---")
            st.markdown("### 🔍 Model Output")
            col1, col2 = st.columns(2)
            
            with col1:
                st.info(f"**Identified Difficulty:**")
                st.subheader(f"`{prediction}`")
                
            with col2:
                if sentiment_score > 0.1:
                    st.success(f"**Sentiment Profile:**\n\nPositive ({sentiment_score:.2f})")
                elif sentiment_score < -0.1:
                    st.error(f"**Sentiment Profile:**\n\nNegative ({sentiment_score:.2f})")
                else:
                    st.warning(f"**Sentiment Profile:**\n\nNeutral ({sentiment_score:.2f})")
                    
            st.markdown("---")
            st.caption("Note: Since this model is trained on synthetic data with specific biases, its predictions mirror those predefined patterns.")
