# 🎓 Student Pass/Fail Predictor

A small web app that predicts whether a student will pass, based on hours studied, attendance and previous marks. It uses a **Logistic Regression** model (scikit-learn) and a **Streamlit** interface.

🔗 **Live demo:** [student-pass-fail-predictor-krishna.streamlit.app]

## What it does

- Takes three inputs through sliders: **hours studied**, **attendance %**, and **previous marks**
- Predicts **PASS or FAIL** and shows the **probability of passing**
- Warns when the model is close to 50/50 (borderline case)
- Shows what the model learned (the weight for each feature)
- Lets you view the training data

## Tech stack

- Python
- Pandas
- scikit-learn (Logistic Regression)
- Streamlit

## How it works

1. `students.csv` is loaded with Pandas.
2. The inputs (`hours_studied`, `attendance`, `prev_marks`) and the target (`passed`) are separated.
3. A Logistic Regression model is trained with `fit()`. `@st.cache_resource` makes sure it trains only once.
4. Slider values are packed into a one-row DataFrame and passed to `predict()` and `predict_proba()`.
5. The result and probability are displayed in the app.




## Project structure

```
├── app.py            # Streamlit app + model training
├── students.csv      # Training data
├── requirements.txt
└── README.md
```

## Credits and learning

This project was built while learning machine learning in class.

Big thanks to my teacher for the guidance.

## What I learned

- The ML pipeline: load data, split into X and y, train, predict, display
- The difference between `predict` (label) and `predict_proba` (confidence)
- How Streamlit reruns the script and why caching matters
- Why model weights on different scales can't be compared directly

## Possible improvements

- Add a train/test split and show accuracy
- Scale the features (`StandardScaler`) to compare weights fairly
- Try a larger real-world dataset
