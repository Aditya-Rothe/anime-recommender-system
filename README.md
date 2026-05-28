# Anime Recommendation System

A production-style Anime Recommendation System built using collaborative filtering and similarity-based recommendation techniques. The project analyzes user interaction patterns to generate personalized anime recommendations and provides an interactive Streamlit dashboard for real-time exploration.

---

## Overview

This project demonstrates the complete machine learning workflow for building a recommendation engine, including:

* Data preprocessing and exploratory data analysis (EDA)
* Sparse user-item matrix construction
* Item-Based Collaborative Filtering using Cosine Similarity
* Recommendation ranking logic
* Interactive Streamlit interface
* External API integration for anime posters and metadata
* Visualization of similarity relationships using Plotly

The application recommends anime titles based on historical user rating behavior and item similarity patterns.

---

## Features

* Personalized anime recommendations
* Item-Based Collaborative Filtering implementation
* Cosine similarity-based recommendation engine
* Interactive recommendation dashboard
* Anime metadata and poster retrieval using Jikan API
* Similarity analysis visualization with Plotly
* Mathematical explanation of recommendation logic
* Responsive Streamlit UI

---

## Tech Stack

### Programming & Data Processing

* Python
* Pandas
* NumPy

### Machine Learning

* Scikit-learn
* Cosine Similarity

### Visualization & UI

* Streamlit
* Plotly

### External APIs

* Jikan API (MyAnimeList)

---

## Machine Learning Workflow

### 1. Data Collection

The project uses anime metadata and user rating datasets containing:

* Anime titles
* Genres
* Ratings
* User interactions

### 2. Data Preprocessing

* Handled missing values
* Cleaned metadata fields
* Filtered active users and popular anime
* Built sparse user-item interaction matrices

### 3. Recommendation Modeling

Implemented:

#### Content-Based Filtering

Recommendations based on anime metadata and genre similarity.

#### Item-Based Collaborative Filtering

Recommendations generated using item-to-item similarity calculated through cosine similarity.

### 4. Similarity Computation

The recommendation engine computes similarity between anime vectors using:

Cosine Similarity:

Similarity(i, j) = (Ri · Rj) / (||Ri|| × ||Rj||)

Where:

* Ri and Rj represent item rating vectors
* Higher similarity indicates stronger recommendation relevance

---

## Dashboard Preview

The Streamlit dashboard includes:

* Anime selection interface
* Real-time recommendation generation
* Similarity score visualization
* Anime posters and metadata
* Technical explanation of the recommendation algorithm

---

## Project Structure

```bash
anime-recommender-system/
│
├── app.py
├── requirements.txt
├── data/
├── notebooks/
├── assets/
├── model_artifacts/
└── .streamlit/
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/Aditya-Rothe/anime-recommender-system.git
cd anime-recommender-system
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Streamlit App

```bash
streamlit run app.py
```

---

## Key Learning Outcomes

This project helped strengthen understanding of:

* Recommendation Systems
* Collaborative Filtering
* Sparse Matrix Handling
* Similarity Metrics
* Machine Learning System Design
* Data Visualization
* Streamlit Deployment Architecture

---

## Future Improvements

Potential upgrades planned for future iterations:

* Hybrid recommendation system
* Matrix Factorization (SVD)
* User authentication and watch history
* Personalized homepage recommendations
* Model optimization for large-scale datasets
* Cloud deployment

---

## Author

Aditya Rothe

GitHub:
[https://github.com/Aditya-Rothe](https://github.com/Aditya-Rothe)

LinkedIn:
[https://www.linkedin.com/in/aditya-rothe](https://www.linkedin.com/in/aditya-rothe)

---
## 🚀 Live Demonstration
👉 **[[Click Here](https://anime-recommender-system-9smavtxfcdwg2cun8wkyys.streamlit.app/)]**
