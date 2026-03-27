# 📚 Learning Difficulty Detector from Student Feedback

Welcome to the end-to-end Machine Learning project that classifies student feedback into actionable learning difficulty categories.

## ✨ Project Features
1. **Synthetic Data Generation:** Generates 10,000+ realistic student feedback rows with spelling mistakes, varying sentence structures, and noise to simulate actual inputs.
2. **Text Preprocessing Pipeline:** Implements lowercase conversion, punctuation removal, tokenization, stop-word removal, and WordNet Lemmatization using `NLTK`.
3. **Machine Learning Classifier:** Trains **Logistic Regression**, **Naive Bayes**, and **Random Forest** algorithms using TF-IDF features. Evaluates them rigorously (Accuracy, Precision, Recall, F1-score).
4. **Sentiment Analysis:** Includes `TextBlob` to assign Sentiment Polarity scores to each feedback block.
5. **Interactive UI App:** Deploys the entire pipeline securely into an aesthetically pleasing **Streamlit** dashboard.

## 📁 Project Structure
- `data_generator.py`: Generates synthetic datasets with realistic text templates, variable topics, and deliberate character/spelling noise.
- `model_pipeline.py`: Contains the `FeedbackModelPipeline` class for text cleaning, TF-IDF vectorization, multiclass training, and inference.
- `app.py`: The main Streamlit dashboard serving (1) EDA, (2) Training Interface, (3) Metrics, and (4) Prediction tools.
- `requirements.txt`: Python package requirements for running the application.

## 🚀 How to Run

1. **Install Requirements:**
   Make sure you are in the project folder, then run:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Streamlit App:**
   ```bash
   streamlit run app.py
   ```

3. **Application Workflow:**
   - **Step 1:** Go to the sidebar, select *1. Data Generation & EDA* and generate the synthetic dataset.
   - **Step 2:** Navigate to *2. Model Training* and hit the Train button. It will test three models, plot confusion matrices, and save the best model locally.
   - **Step 3:** Navigate to *3. Evaluation Metrics* to compare how each algorithm performed on the synthetic feedback data. 
   - **Step 4:** Deploy into *4. Prediction App* and write your own custom feedback (e.g. "I didn't understand pointers and the pace of the lecture was fast") to test the ML capabilities!

Enjoy classifying!
