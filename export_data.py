import pandas as pd
from data_generator import generate_synthetic_data

print("Generating 10,000 synthetic records...")
df = generate_synthetic_data(10000)
df.to_csv("synthetic_student_feedback.csv", index=False)
print("Successfully saved to synthetic_student_feedback.csv")
