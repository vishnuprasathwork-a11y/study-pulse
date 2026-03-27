import pandas as pd
import numpy as np
import random
import string

def generate_synthetic_data(num_samples=10000):
    categories = [
        "Concept not clear",
        "Fast teaching pace",
        "Lack of practice",
        "Language barrier",
        "No issue / Positive" 
    ]
    
    # Base templates highlighting different contexts
    templates = {
        "Concept not clear": [
            "I didn't understand the concept of {topic}.",
            "The explanation for {topic} was very confusing.",
            "Still not clear about {topic}.",
            "Hard to grasp {topic}.",
            "Could you explain {topic} again? I am lost.",
            "I am finding {topic} very difficult to follow.",
            "The class on {topic} was not clear at all.",
            "I need more examples for {topic} to understand it.",
            "I am completely confused about {topic}.",
            "The transition into {topic} made no sense to me."
        ],
        "Fast teaching pace": [
            "You are going too fast.",
            "The pace is too quick for me.",
            "Please slow down, I can't catch up.",
            "Moving entirely too rapidly.",
            "Too fast to take notes.",
            "I feel left behind because the speed is immense.",
            "Could you reduce the speed of the lectures?",
            "The instructor rushes through the material.",
            "I wish we spent more time on topics instead of rushing."
        ],
        "Lack of practice": [
            "We need more practice problems.",
            "Not enough hands-on exercises.",
            "I wish we had more examples to practice.",
            "More assignments would help.",
            "Theoretical but lacks practical application.",
            "We aren't solving enough practical questions.",
            "Please provide more mock tests.",
            "More lab sessions would be greatly beneficial."
        ],
        "Language barrier": [
            "The accent is hard to understand.",
            "Difficult words were used, I don't follow.",
            "Language is a bit tough to interpret.",
            "Can we have simpler English?",
            "I struggle with the vocabulary used in class.",
            "The technical jargon is too heavy.",
            "It's hard to follow the complex sentences used."
        ],
        "No issue / Positive": [
            "Everything is great.",
            "The class is very well structured.",
            "I understand the material perfectly.",
            "Great teaching!",
            "No issues, keeping up well.",
            "Awesome course.",
            "Very clear and concise.",
            "The assignments for {topic} were very helpful."
        ]
    }
    
    topics = [
        "calculus", "machine learning", "grammar", "pointers", 
        "thermodynamics", "organic chemistry", "history", "neural networks",
        "data structures", "algorithms", "algebra", "physics", "database systems"
    ]
    
    adverbs = ["really ", "very ", "extremely ", "so ", "quite ", ""]
    
    def add_noise(text):
        if random.random() < 0.1:
            # Drop a random char
            if len(text) > 5:
                idx = random.randint(1, len(text)-2)
                text = text[:idx] + text[idx+1:]
        if random.random() < 0.1:
            # spelling mistake (swap adjacent)
            if len(text) > 5:
                idx = random.randint(1, len(text)-3)
                text = text[:idx] + text[idx+1] + text[idx] + text[idx+2:]
        if random.random() < 0.4:
            # lowercase everything
            text = text.lower()
        if random.random() < 0.2:
            # remove punctuation
            text = text.replace('.', '').replace('?', '').replace(',', '')
        return text

    data = []
    
    for _ in range(num_samples):
        # Weighted choice can be used, but equal probability is fine
        label = random.choice(categories)
        template = random.choice(templates[label])
        
        # Insert variables
        if "{topic}" in template:
            text = template.replace("{topic}", random.choice(topics))
        else:
            text = template
            
        # Add random modifier if no topic
        if random.random() < 0.3 and not text.startswith("I "):
            text = random.choice(adverbs) + text
            
        # Apply noise
        text = add_noise(text)
        
        data.append({"feedback_text": text, "difficulty_label": label})
        
    df = pd.DataFrame(data)
    # Shuffle the dataset
    df = df.sample(frac=1).reset_index(drop=True)
    return df
