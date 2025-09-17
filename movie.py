from flask import Flask, render_template, request
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ---------------------------
# Step 1: Load data
# ---------------------------
data = {
    "Title": [
        "L2: Empuraan", "Thudarum", "Lokah - Chapter 1: Chandra", "Rekhachithram",
        "Officer on Duty", "Alappuzha Gymkhana", "Hridayapoorvam", "Bromance",
        "Padakkalam", "Good Bad Ugly"
    ],
    "Shebin": [7, 8, 8, 7, 7, 4, 7, 6, 7, 5],
    "Salahudheen": [7, 8, 8.2, 7.7, 7.8, 6.5, 7.2, 5, 7.4, 6],
    "Rohit": [5, 7, 7.5, 7, 7.5, 6, 0, 0, 0, 0],
    "Meera": [7, 7, 9, 9, 8.5, 0, 5, 2, 9, 0],
    "Alen": [3, 8, 8, 6, 5, 6, 8, 3, 6, 1],
    "Anand": [4, 6, 0, 7, 7, 6, 6, 2, 7, 2],
    "abhishek krishna": [7, 7, 7, 6, 6, 7, 6, 6, 5, 5],
    "Aromal": [4, 6, 10, 0, 0, 0, 0, 0, 6, 0],
    "Gayathry": [7, 8, 8, 7, 4, 6, 6, 5, 8, 0],
    "Mathew": [7, 9, 8, 7, 5, 6, 6, 5, 7, 3],
    "Abhinav": [5, 9, 8, 6, 8, 7, 5, 2, 9, 3],
    "Megha": [9, 8, 9, 7, 9, 8, 8, 7, 6, 6],
    "Steev Thomas": [7, 9, 6, 8.5, 6.5, 5.5, 7, 7, 7.5, 4],
    "Akhil": [8, 6, 5, 3, 10, 4, 9, 8, 9, 2],
    "aiswarya": [7, 9, 10, 7, 9, 5, 8, 4, 9, 6]
}

df_original = pd.DataFrame(data)
movie_user_matrix = df_original.set_index('Title')
movie_similarity = cosine_similarity(movie_user_matrix)
movie_similarity_df = pd.DataFrame(movie_similarity, index=movie_user_matrix.index, columns=movie_user_matrix.index)

# lowercase mapping for case-insensitive search
title_mapping = {title.lower(): title for title in movie_similarity_df.index}

# ---------------------------
# Step 2: Recommendation function
# ---------------------------
def recommend_movies(movie_name, top_n=5):
    movie_key = movie_name.lower()
    if movie_key not in title_mapping:
        return None
    
    movie_actual = title_mapping[movie_key]
    sim_scores = movie_similarity_df[movie_actual].sort_values(ascending=False)
    sim_scores = sim_scores.drop(movie_actual).head(top_n)
    
    recommendations = [(title, round(score, 2)) for title, score in sim_scores.items()]
    return recommendations

# ---------------------------
# Step 3: Flask routes
# ---------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = None
    if request.method == "POST":
        movie_name = request.form.get("movie_name")
        recommendations = recommend_movies(movie_name)
    
    return render_template("index.html", recommendations=recommendations)

if __name__ == "__main__":
    app.run(debug=True)
