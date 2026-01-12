import streamlit as st
import requests

st.set_page_config(page_title="Vietnamese RAG", layout="wide")
BACKEND_URL = "http://backend:8000"

st.title("🤖 Trợ lý AI Nội bộ (Qwen 2.5 + BGE-M3)")

tab1, tab2 = st.tabs(["💬 Chat", "📂 Training"])

with tab1:
    if "messages" not in st.session_state: st.session_state.messages = []
    for m in st.session_state.messages:
        with st.chat_message(m["role"]): st.markdown(m["content"])

    if prompt := st.chat_input("Hỏi tôi..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"): st.markdown(prompt)
        
        # Gọi API Backend
        try:
            res = requests.post(f"{BACKEND_URL}/chat", data={"query": prompt}).json()
            ans = res["answer"]
            with st.chat_message("assistant"): st.markdown(ans)
            st.session_state.messages.append({"role": "assistant", "content": ans})
        except:
            st.error("Lỗi kết nối Backend!")

with tab2:
    st.header("Tải tài liệu PDF lên")
    uploaded_file = st.file_uploader("Chọn file", type="pdf")
    if st.button("Nạp vào bộ não") and uploaded_file:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
        with st.spinner("Đang xử lý..."):
            response = requests.post(f"{BACKEND_URL}/upload", files=files)
            if response.status_code == 200:
                try:
                    res = response.json()
                    if res.get("status") == "success":
                        st.success(f"Đã nạp thành công {res['chunks']} đoạn văn!")
                    else:
                        st.error(f"Lỗi backend: {res.get('message')}")
                except Exception:
                    st.error("Backend trả về dữ liệu không hợp lệ.")
            else:
                st.error(f"Lỗi kết nối server (Mã lỗi: {response.status_code})")