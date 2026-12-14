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
    page_title="AI日記",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .login-card {
        max-width: 440px;
        margin: 2.5rem auto 1rem auto;
        padding: 2rem 2.2rem;
        border-radius: 16px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background-color: rgba(128, 128, 128, 0.05);
    }
    .home-banner {
        padding: 1.5rem 1.8rem;
        border-radius: 16px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background-color: rgba(128, 128, 128, 0.06);
        margin-bottom: 1.5rem;
    }
    .sidebar-title {
        font-size: 1.2rem;
        font-weight: 700;
        margin-bottom: 0.15rem;
    }
    [data-testid="stSidebar"] > div:first-child {
        display: flex;
        flex-direction: column;
        height: 100vh;
        padding-top: 1rem;
        padding-bottom: 0.85rem;
    }
    [data-testid="stSidebarUserContent"] {
        display: flex;
        flex-direction: column;
        flex: 1;
        justify-content: space-between;
    }
    .sidebar-footer-box {
        border-top: 1px solid rgba(128, 128, 128, 0.22);
        padding-top: 0.7rem;
        margin-top: 0.75rem;
    }
    .avatar-circle {
        width: 34px;
        height: 34px;
        border-radius: 50%;
        background-color: rgba(128, 128, 128, 0.25);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.95rem;
    }
    .user-name-label {
        font-weight: 600;
        font-size: 0.96rem;
        line-height: 34px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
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
# 4. Session State 與帳號 / 資料管理
# ==========================================
PAGE_HOME = "首頁"
PAGE_DIARY = "AI寫日記"
PAGE_CHAT = "AI對話"
PAGE_STATS = "數據"

if "current_user" not in st.session_state:
    st.session_state.current_user = None

if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "login"

if "registered_accounts" not in st.session_state:
    st.session_state.registered_accounts = {
        "demo": "1234"
    }

if "user_db" not in st.session_state:
    st.session_state.user_db = {}

if "active_page" not in st.session_state:
    st.session_state.active_page = PAGE_HOME

if "ai_tone" not in st.session_state:
    st.session_state.ai_tone = "溫柔陪伴"

if "show_sidebar_settings" not in st.session_state:
    st.session_state.show_sidebar_settings = False

def navigate_to(page_name: str):
    st.session_state.active_page = page_name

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
            "reply": "太替你開心了！前面花時間找問題的努力都沒有白費，好好享受這份成就感吧！",
        },
        {
            "timestamp": (now - timedelta(days=1)).strftime("%Y-%m-%d %H:%M"),
            "content": "睡眠有點不足，白天上課精神不太集中，決定今晚早點關掉手機休息。",
            "emotion": "疲憊",
            "score": -1,
            "keywords": ["睡眠不足", "精神不集中", "早點休息"],
            "reply": "身體已經在提醒你需要充電了，今晚放心把待辦放一邊，好好睡一覺吧。",
        },
    ]
    st.session_state.user_db[username]["entries"] = demo_entries
    st.session_state.user_db[username]["last_analysis"] = demo_entries[-1]

def render_nav_item(label: str, page_target: str, key: str):
    """與主畫面風格一致的側邊欄導覽按鈕"""
    is_active = st.session_state.active_page == page_target
    if st.button(
        label,
        key=key,
        use_container_width=True,
        type="primary" if is_active else "secondary",
    ):
        navigate_to(page_target)
        st.rerun()

client = get_gemini_client()

# ==========================================
# 5. 獨立登入 / 註冊畫面（未登入時）
# ==========================================
if not st.session_state.current_user:
    if not client:
        st.warning("⚠️ 尚未偵測到 `GEMINI_API_KEY`。請在 Streamlit Cloud 的 Settings → Secrets 中設定 `GEMINI_API_KEY = \"你的金鑰\"`。")

    st.markdown('<div class="login-card">', unsafe_allow_html=True)
    st.markdown("### 🌿 AI日記")

    mode_col1, mode_col2 = st.columns(2)
    with mode_col1:
        if st.button(
            "登入帳號",
            use_container_width=True,
            type="primary" if st.session_state.auth_mode == "login" else "secondary",
        ):
            st.session_state.auth_mode = "login"
            st.rerun()
    with mode_col2:
        if st.button(
            "註冊新帳號",
            use_container_width=True,
            type="primary" if st.session_state.auth_mode == "register" else "secondary",
        ):
            st.session_state.auth_mode = "register"
            st.rerun()

    st.write("")

    if st.session_state.auth_mode == "login":
        with st.form("standalone_login_form"):
            username_input = st.text_input("帳號", placeholder="請輸入帳號")
            password_input = st.text_input("密碼", type="password", placeholder="請輸入密碼")
            submitted = st.form_submit_button("登入", type="primary", use_container_width=True)
            if submitted:
                clean_user = username_input.strip()
                if not clean_user or not password_input:
                    st.warning("請輸入帳號與密碼。")
                elif clean_user not in st.session_state.registered_accounts:
                    st.error("找不到此帳號，請先點選上方「註冊新帳號」。")
                elif st.session_state.registered_accounts[clean_user] != password_input:
                    st.error("密碼錯誤，請重新輸入。")
                else:
                    st.session_state.current_user = clean_user
                    init_user_space(clean_user)
                    navigate_to(PAGE_HOME)
                    st.rerun()
    else:
        with st.form("standalone_register_form"):
            new_user = st.text_input("設定新帳號", placeholder="請輸入新帳號")
            new_pwd = st.text_input("設定密碼", type="password", placeholder="至少 4 個字元")
            confirm_pwd = st.text_input("再次確認密碼", type="password", placeholder="請再次輸入密碼")
            reg_submitted = st.form_submit_button("建立帳號並進入", type="primary", use_container_width=True)
            if reg_submitted:
                clean_new_user = new_user.strip()
                if not clean_new_user:
                    st.warning("請輸入帳號名稱。")
                elif len(new_pwd) < 4:
                    st.warning("密碼長度至少需要 4 個字元。")
                elif new_pwd != confirm_pwd:
                    st.error("兩次輸入的密碼不一致。")
                elif clean_new_user in st.session_state.registered_accounts:
                    st.error("這個帳號已經被註冊過了，請改用其他帳號或直接登入。")
                else:
                    st.session_state.registered_accounts[clean_new_user] = new_pwd
                    init_user_space(clean_new_user)
                    st.session_state.current_user = clean_new_user
                    navigate_to(PAGE_HOME)
                    st.rerun()

    st.divider()
    if st.button("✨ 訪客快速體驗", use_container_width=True):
        st.session_state.current_user = "訪客使用者"
        init_user_space("訪客使用者")
        navigate_to(PAGE_HOME)
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# ==========================================
# 6. 已登入：與主畫面風格一致的左側工具欄
# ==========================================
current_user = st.session_state.current_user
init_user_space(current_user)
user_data = st.session_state.user_db[current_user]

with st.sidebar:
    st.markdown('<div class="sidebar-title">🌿 AI日記</div>', unsafe_allow_html=True)
    st.caption(f"目前帳號：{current_user}")
    st.divider()

    render_nav_item("🏠 首頁", PAGE_HOME, "sb_nav_home")
    render_nav_item("✍️ AI寫日記", PAGE_DIARY, "sb_nav_diary")
    render_nav_item("💬 AI對話", PAGE_CHAT, "sb_nav_chat")
    render_nav_item("📊 數據", PAGE_STATS, "sb_nav_stats")

    st.markdown('<div class="sidebar-footer-box"></div>', unsafe_allow_html=True)
    if st.session_state.show_sidebar_settings:
        st.session_state.ai_tone = st.selectbox(
            "AI 回饋語氣",
            options=["溫柔陪伴", "理性客觀", "簡短精煉"],
            index=["溫柔陪伴", "理性客觀", "簡短精煉"].index(st.session_state.ai_tone),
        )
        set_c1, set_c2 = st.columns(2)
        with set_c1:
            if st.button("載入範例", key="sb_demo_btn", use_container_width=True):
                load_demo_data(current_user)
                st.rerun()
        with set_c2:
            if st.button("登出", key="sb_logout_btn", use_container_width=True):
                st.session_state.current_user = None
                st.session_state.auth_mode = "login"
                st.session_state.active_page = PAGE_HOME
                st.session_state.show_sidebar_settings = False
                st.rerun()

    f_avatar, f_name, f_gear = st.columns([1.2, 4.8, 1.
