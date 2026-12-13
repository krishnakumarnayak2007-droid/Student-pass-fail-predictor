import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title = "Student Pass Predictor",page_icon="🎓")
st.title("🎓 will this Stuent Pass?")
st.write("This is the Logistic Regression Model")

@st.cache_resource
def load_model():
    students = pd.read_csv("students.csv")
    x = students[["hours_studied","attendance","prev_marks"]]
    y = students["passed"]
    model = LogisticRegression(max_iter=1000)
    model.fit(x,y)
    return model,students

model,students=load_model()

st.subheader("Enter the student's details")

hours=st.slider("Hours studied",0.0,10.0,5.0,step=0.1)
attendance = st.slider("Attendance",40,100,75)
prev_marks = st.slider("Previous marks",0,100,60)

if st.button("Predict", type="primary"):

    one_student=pd.DataFrame(
        [[hours,attendance,prev_marks]],
        columns=["hours_studied","attendance","prev_marks"],
    )
    prediction = model.predict(one_student)[0]
    chance = model.predict_proba(one_student)[0][1]

    st.divider()

    if prediction == 1:
        st.success(f'### PASS - {chance:.1%} confident')
    else:
        st.error(f'### FAIL - {1 - chance:.1%} confident')

    st.progress(float(chance))
    st.caption(f"Chance of passing : {chance:.1%}")

    if 0.40 < chance < 0.60:
        st.warning(
            "The model is close to 50/50 here — it is honestly unsure. "
            "A hand-written if/else rule could never tell you that."
        )    

with st.expander("What did the model actually learn?"):
    weights = pd.DataFrame(
        {
            "column":["hours_studied","attendance","prev_marks"],
            "weight": model.coef_[0].round(3),
        }
    )
    st.table(weights)
    st.caption(
        "These three numbers are the whole model. Careful: they are on"
        "different scales, so you cannot compare them directly."
    )

with st.expander("see the training data"):
    st.write(f"{len(students)} students")
    st.dataframe(students,height=260)

st.divider()
st.caption("Built live in class with my teacher codeWithShivah")    