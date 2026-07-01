import streamlit as st
import requests
import json

# 页面配置
st.set_page_config(page_title="Smart Notes RAG", page_icon="🧠", layout="wide")

st.title("🧠 智能笔记整理助手 (RAG)")
st.caption("基于 LangChain + Qdrant + 通义千问构建")

# 侧边栏：文件上传
with st.sidebar:
    st.header("📁 知识库管理")
    uploaded_file = st.file_uploader("上传你的笔记 (PDF/TXT/MD)", type=['pdf', 'txt', 'md'])

    if uploaded_file is not None:
        if st.button("上传并解析"):
            with st.spinner("正在解析和向量化，请稍候..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                try:
                    response = requests.post("http://localhost:8000/upload", files=files)
                    if response.status_code == 200:
                        st.success(response.json()["message"])
                    else:
                        st.error(f"上传失败: {response.json()['detail']}")
                except Exception as e:
                    st.error(f"无法连接到后端服务: {e}")

# 主区域：聊天界面
if "messages" not in st.session_state:
    st.session_state.messages = []

# 展示历史消息
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("查看参考来源"):
                for i, src in enumerate(message["sources"]):
                    st.markdown(f"**来源 {i + 1}** ({src['metadata'].get('source', '未知')})")
                    st.info(src['content'])

# 用户输入
if prompt := st.chat_input("请问关于你的笔记有什么问题？"):
    # 显示用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 请求后端并显示 AI 回复
    with st.chat_message("assistant"):
        with st.spinner("正在检索笔记并思考..."):
            try:
                payload = {"question": prompt}
                response = requests.post("http://localhost:8000/chat", json=payload)

                if response.status_code == 200:
                    data = response.json()
                    answer = data["answer"]
                    sources = data["source_documents"]

                    st.markdown(answer)
                    if sources:
                        with st.expander("查看参考来源"):
                            for i, src in enumerate(sources):
                                st.markdown(f"**来源 {i + 1}**")
                                st.info(src['content'])

                    # 保存到历史
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                else:
                    st.error("后端返回错误")
            except Exception as e:
                st.error(f"请求失败: {e}")
