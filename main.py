
# simulation for the complaints db

complaints_db = [
    {
        "text": "Lab computers are not working",
        "solution": "Send request to IT support"
    },
    {
        "text": "Air conditioning in lecture hall is broken",
        "solution": "Notify maintenance department"
    },
    {
        "text": "Problem with exam grading",
        "solution": "Forward complaint to course instructor"
    }
]

# transform the complaints into vector representations using a pre-trained model

from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

texts = [c["text"] for c in complaints_db]

embeddings = model.encode(texts)

from sklearn.metrics.pairwise import cosine_similarity



def find_similar_complaint(new_complaint):

    new_embedding = model.encode([new_complaint])

    similarities = cosine_similarity(new_embedding, embeddings)

    index = np.argmax(similarities)

    return complaints_db[index]

def recommend_solution(new_complaint):

    similar = find_similar_complaint(new_complaint)

    return similar["solution"]

complaint = "The computers in the lab are broken"

solution = recommend_solution(complaint)

print("Recommended Action:")
print(solution)


complaint = "The computers in the lab are broken"

solution = recommend_solution(complaint)

print("Recommended Action:")
print(solution)

# try another examples
# complaint = "The air conditioning in the lecture hall is not working"

# solution = recommend_solution(complaint)

# print("Recommended Action:")
# print(solution)


# complaint = "I have an issue with my exam grading"

# solution = recommend_solution(complaint)

# print("Recommended Action:")
# print(solution)