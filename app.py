import os
import json
from datetime import datetime, timedelta
import pandas as pd
import plotly.express as px
import streamlit as st
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# ==========================================
# 1. 頁面基本設定與自訂樣式
# ==========================================
st.set_page_config(
    page_title="看得見情緒變化的 AI 日記",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .sidebar-brand {
        font-size: 1.35rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    @media (prefers-color-scheme: dark) {
        .sidebar-brand {
            color: #F8FAFC;
        }
    }
    .metric-card {
        background-color: rgba(128, 128, 128, 0.08);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        border: 1px solid rgba(128, 128, 128, 0.18);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 2. 結構化輸出 Schema (Pydantic)
# ==========================================
class DiaryAnalysis(BaseModel):
    primary_emotion: str = Field(
        description="主要情緒標籤，例如：平靜、開心、焦慮、疲憊、失落、期待、生氣"
    )
    sentiment_score: int = Field(
        description="情緒正負向分數，範圍 -5（極度低落/焦慮）到 +5（極度開心/充滿能量），0 為平靜中性"
    )
    keywords: list[str] = Field(
        description="從日記中萃取出 2 到 4 個核心事件或情緒關鍵詞"
    )
    empathy_reply: str = Field(
        description="根據指定語氣給予使用者的溫暖同理回饋（約 80-150 字），結尾可附帶一個溫和的引導問題"
    )

# ==========================================
# 3. Gemini API 初始化與呼叫函式
# ==========================================
MODEL_NAME = "gemini-3.5-flash-lite"

def get_gemini_client():
    api_key = None
    try:
        if "GEMINI_API_KEY" in st.secrets:
            api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    if not api_key:
        api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)

def analyze_diary_entry(client, content: str, tone: str) -> DiaryAnalysis:
    tone_prompts = {
        "溫柔陪伴": "語氣像一位溫暖、有耐心的心理陪伴夥伴，先接住對方的情緒，給予肯定與安撫，不急著說教。",
        "理性客觀": "語氣冷靜、清晰且具支持性，幫助使用者客觀梳理事件因果與壓力來源，提供溫和的思考視角。",
        "簡短精煉": "語氣精簡真誠，用 2 到 3 句話點出核心感受並給予鼓勵，不長篇大論。",
    }
    system_instruction = (
        "你是一個『看得見情緒變化的 AI 日記』分析助手。"
        f"目前的回饋語氣設定為【{tone}】：{tone_prompts.get(tone, '')} "
        "請分析使用者的日記內容，並嚴格依照指定的 JSON Schema 回傳結果。"
    )
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=content,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=DiaryAnalysis,
            temperature=0.7,
        ),
    )
    data = json.loads(response.text)
    return DiaryAnalysis(**data)

def generate_chat_reply(client, user_msg: str, chat_history: list, latest_diary: dict | None, tone: str) -> str:
    context_text = "使用者目前尚未提交今日日記。"
    if latest_diary:
        context_text = (
            f"使用者最近一篇日記時間：{latest_diary['timestamp']}\n"
            f"日記內容：{latest_diary['content']}\n"
            f"AI 辨識主要情緒：{latest_diary['emotion']}（情緒分數：{latest_diary['score']}）"
        )

    system_instruction = (
        "你是一位具備對話記憶的 AI 情緒日記陪伴者。"
        f"請維持【{tone}】的風格與使用者對話。回覆請自然真誠、貼近生活，避免過度制式或診斷醫療建議。\n"
        f"以下是使用者的最新日記背景資訊，請在對話中自然參考並延續脈絡：\n{context_text}"
    )

    contents = []
    for msg in chat_history[-10:]:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_msg)]))

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.75,
        ),
    )
    return response.text

# ==========================================
# 4. Session State 與多帳號資料隔離管理
# ==========================================
if "current_user" not in st.session_state:
    st.session_state.current_user = None

if "user_db" not in st.session_state:
    st.session_state.user_db = {}

if "active_page" not in st.session_state:
    st.session_state.active_page = "✍️ 寫下日記"

if "ai_tone" not in st.session_state:
    st.session_state.ai_tone = "溫柔陪伴"

def init_user_space(username: str):
    if username not in st.session_state.user_db:
        st.session_state.user_db[username] = {
            "entries": [],
            "chat_history": [],
            "last_analysis": None,
        }

def load_demo_data(username: str):
    now = datetime.now()
    demo_entries = [
        {
            "timestamp": (now - timedelta(days=4)).strftime("%Y-%m-%d %H:%M"),
            "content": "這週開始準備期末專題，題目方向終於跟組員討論定案了，雖然有點緊張但覺得很有方向感。",
            "emotion": "期待",
            "score": 3,
            "keywords": ["期末專題", "討論定案", "方向感"],
            "reply": "能和夥伴一起把方向確定下來真的很棒！這份踏實感會是接下來前進的好動力。",
        },
        {
            "timestamp": (now - timedelta(days=3)).strftime("%Y-%m-%d %H:%M"),
            "content": "今天程式一直報錯，改了好久都找不到原因，傍晚去操場走了一圈才覺得好一點。",
            "emotion": "焦慮",
            "score": -2,
            "keywords": ["程式報錯", "卡關", "散步調整"],
            "reply": "卡關的時候願意先離開螢幕去走走，是很棒的自我照顧方式，休息一下靈感常會自己跑出來。",
        },
        {
            "timestamp": (now - timedelta(days=2)).strftime("%Y-%m-%d %H:%M"),
            "content": "昨天卡住的 API 終於串接成功了！看到畫面跑出來的那一刻超有成就感。",
            "emotion": "開心",
            "score": 4,
            "keywords": ["串接成功", "成就感", "突破"],
            "reply": "太替你開心了！前面
