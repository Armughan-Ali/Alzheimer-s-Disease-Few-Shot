import random
import torch

def create_episode(dataset, n_classes, n_shots):
    # Randomly sample n_classes from the dataset
    classes = random.sample(dataset, n_classes)
    
    # For each class, sample n_shots examples
    support_set = []
    query_set = []
    for cls in classes:
        selected_examples = random.sample(cls, n_shots + 15)  # Add 15 for query
        support_set.extend(selected_examples[:n_shots])
        query_set.extend(selected_examples[n_shots:])
    
    return support_set, query_set

# Example usage
# Let's assume dataset is a list of lists, where each list contains examples for a class
dataset = [[torch.randn(3, 224, 224)] * 20 for _ in range(5)]  # 5 classes, 20 samples each
support_set, query_set = create_episode(dataset, n_classes=3, n_shots=5)
