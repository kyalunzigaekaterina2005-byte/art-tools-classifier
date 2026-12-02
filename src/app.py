import os
import requests
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
API_USER = os.getenv("API_USER", "admin")
API_PASSWORD = os.getenv("API_PASSWORD", "secret123")

LABELS_RU = {
    "brushes": "Кисти (brushes)",
    "paints": "Краски (paints)",
    "palette": "Палитра (palette)",
    "pencils": "Карандаши (pencils)",
}

st.set_page_config(page_title="Классификатор арт-инструментов", layout="centered")
st.title("Распознавание художественных принадлежностей")
st.write("Загрузите фотографию инструмента (кисти, краски, палитра или карандаши), чтобы нейросеть определила класс.")

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Статус сервиса")
    try:
        info_resp = requests.get(f"{API_URL}/info", timeout=3)
        if info_resp.status_code == 200:
            info = info_resp.json()
            st.success("API онлайн")
            st.write(f"**Модель:** {info.get('model')}")
            st.write(f"**Классы:** {', '.join(info.get('classes', []))}")
        else:
            st.warning(f"API ответил кодом {info_resp.status_code}")
    except requests.exceptions.RequestException:
        st.error("API недоступен")

uploaded_file = st.file_uploader("Выберите изображение (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    st.image(uploaded_file, caption=f"Файл: {uploaded_file.name}", width=320)

if st.button("Распознать", type="primary"):
    if uploaded_file is None:
        st.warning("Сначала выберите и загрузите изображение!")
    else:
        with st.spinner("Анализируем изображение через API..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                resp = requests.post(
                    f"{API_URL}/predict",
                    files=files,
                    auth=(API_USER, API_PASSWORD),
                    timeout=10
                )

                if resp.status_code == 200:
                    data = resp.json()
                    pred_raw = data["prediction"]
                    pred_label = LABELS_RU.get(pred_raw, pred_raw)
                    conf_pct = data["confidence"] * 100

                    st.success(f"Результат: **{pred_label}** (уверенность: **{conf_pct:.1f}%**)")

                    st.subheader("Распределение вероятностей (Top-K)")
                    df = pd.DataFrame(data["top_k"])
                    df["Класс"] = df["class"].map(lambda c: LABELS_RU.get(c, c))
                    df["Вероятность"] = df["confidence"]
                    st.bar_chart(df.set_index("Класс")["Вероятность"])

                    st.session_state.history.insert(0, {
                        "Файл": uploaded_file.name,
                        "Предсказание": pred_label,
                        "Уверенность": f"{conf_pct:.1f}%"
                    })
                else:
                    try:
                        err_msg = resp.json().get("error", "Неизвестная ошибка")
                    except Exception:
                        err_msg = resp.text
                    st.error(f"Ошибка API (код {resp.status_code}): {err_msg}")

            except requests.exceptions.ConnectionError:
                st.error("Не удалось подключиться к API. Убедитесь, что запущен сервер FastAPI.")
            except requests.exceptions.Timeout:
                st.error("Превышено время ожидания ответа от сервера.")

if st.session_state.history:
    st.divider()
    st.subheader("История проверок")
    st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)