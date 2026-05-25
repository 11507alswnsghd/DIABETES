import streamlit as st
import pandas as pd
import numpy as np
import joblib

# =========================
# 모델 및 스케일러 불러오기
# =========================
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("diabetes_scaler.pkl")

# =========================
# 페이지 설정
# =========================
st.set_page_config(
    page_title="당뇨 예측 시스템",
    page_icon="🩺",
    layout="centered"
)

# =========================
# 제목
# =========================
st.title("🩺 당뇨 예측 시스템")
st.write("건강 정보를 입력하면 당뇨 여부를 예측합니다.")

st.divider()

# =========================
# 사용자 입력
# =========================
preg = st.number_input("임신횟수", min_value=0, step=1)

glucose = st.number_input(
    "포도당농도",
    min_value=0.0,
    format="%.1f"
)

bp = st.number_input(
    "혈압",
    min_value=0.0,
    format="%.1f"
)

skin = st.number_input(
    "피부두께",
    min_value=0.0,
    format="%.1f"
)

insulin = st.number_input(
    "인슐린",
    min_value=0.0,
    format="%.1f"
)

bmi = st.number_input(
    "체질량지수(BMI)",
    min_value=0.0,
    format="%.1f"
)

dpf = st.number_input(
    "당뇨가족력",
    min_value=0.0,
    format="%.3f"
)

age = st.number_input(
    "나이",
    min_value=0,
    step=1
)

st.divider()

# =========================
# 예측 버튼
# =========================
if st.button("🔍 당뇨 예측하기"):

    # -------------------------
    # 입력 데이터 생성
    # -------------------------
    input_data = pd.DataFrame(
        [[preg, glucose, bp, skin, insulin, bmi, dpf, age]],
        columns=[
            '임신횟수',
            '포도당농도',
            '혈압',
            '피부두께',
            '인슐린',
            '체질량지수',
            '당뇨가족력',
            '나이'
        ]
    )

    # -------------------------
    # 파생 변수 생성
    # -------------------------
    input_data['대사위험점수'] = input_data[
        ['포도당농도', '혈압', '체질량지수']
    ].sum(axis=1)

    input_data['신체지수합'] = (
        input_data['체질량지수']
        + input_data['피부두께']
        + input_data['임신횟수']
    )

    input_data['인슐린포도당'] = (
        input_data['인슐린']
        * input_data['포도당농도']
    )

    input_data['유전연령'] = (
        input_data['당뇨가족력']
        + input_data['나이']
    )

    input_data['기초대사합'] = (
        input_data['혈압']
        + input_data['피부두께']
    )

    input_data['고위험나이'] = (
        input_data['나이'] >= 45
    ).astype(int)

    # -------------------------
    # 스케일링
    # -------------------------
    input_scaled = scaler.transform(input_data)

    # -------------------------
    # 예측
    # -------------------------
    predicted = model.predict(input_scaled)
    prob = model.predict_proba(input_scaled)

    diabetes_prob = prob[0][1] * 100

    # -------------------------
    # 결과 출력
    # -------------------------
    st.subheader("📊 예측 결과")

    if predicted[0] == 1:
        st.error("⚠️ 당뇨로 예측됩니다.")
    else:
        st.success("✅ 정상으로 예측됩니다.")

    st.metric(
        label="당뇨 확률",
        value=f"{diabetes_prob:.1f}%"
    )

    # 진행바
    st.progress(float(prob[0][1]))

    # 입력 데이터 확인
    with st.expander("입력 데이터 보기"):
        st.dataframe(input_data)