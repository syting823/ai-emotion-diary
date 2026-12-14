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

    f_avatar, f_name, f_gear = st.columns([1.2, 4.8, 1.5])
    initial_char = current_user[0].upper() if current_user else "U"
    with f_avatar:
        st.markdown(f'<div class="avatar-circle">{initial_char}</div>', unsafe_allow_html=True)
    with f_name:
        st.markdown(f'<div class="user-name-label">{current_user}</div>', unsafe_allow_html=True)
    with f_gear:
        if st.button("⚙", key="sb_gear_btn", use_container_width=True, help="設定與帳號"):
            st.session_state.show_sidebar_settings = not st.session_state.show_sidebar_settings
            st.rerun()

if not client:
    st.warning("⚠️ 尚未偵測到 `GEMINI_API_KEY`。請在 Streamlit Cloud 的 Settings → Secrets 中設定 `GEMINI_API_KEY = \"你的金鑰\"`。")

# ==========================================
# 7. 首頁：直接點擊進入各功能
# ==========================================
if st.session_state.active_page == PAGE_HOME:
    st.markdown(
        f"""
        <div class="home-banner">
            <h2 style="margin:0 0 0.35rem 0;">👋 歡迎回來，{current_user}</h2>
            <p style="margin:0; opacity:0.88;">請直接點選下方功能卡片，或使用左側選單進入各個功能。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("功能選單")
    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.markdown("### ✍️ AI寫日記")
            st.write("寫下今天的心情與事件，由 AI 分析情緒分數、關鍵詞並給予溫暖回饋。")
            if st.button("進入 AI寫日記 →", key="home_to_diary", type="primary", use_container_width=True):
                navigate_to(PAGE_DIARY)
                st.rerun()

    with col2:
        with st.container(border=True):
            st.markdown("### 💬 AI對話")
            st.write("延續你剛寫下的日記記憶與情緒背景，進行自然的連續對話與心情梳理。")
            if st.button("進入 AI對話 →", key="home_to_chat", type="primary", use_container_width=True):
                navigate_to(PAGE_CHAT)
                st.rerun()

    with col3:
        with st.container(border=True):
            st.markdown("### 📊 數據")
            st.write("透過情緒折線圖、情緒分布統計與每日日記回顧，看見自己的情緒與生活軌跡。")
            if st.button("進入 數據 →", key="home_to_stats", type="primary", use_container_width=True):
                navigate_to(PAGE_STATS)
                st.rerun()

    st.divider()
    s1, s2, s3 = st.columns(3)
    s1.metric("已記錄日記", f"{len(user_data['entries'])} 篇")
    s2.metric("對話累積則數", f"{len(user_data['chat_history'])} 則")
    latest_emotion = user_data["last_analysis"]["emotion"] if user_data["last_analysis"] else "尚未記錄"
    s3.metric("最近辨識情緒", latest_emotion)

# ==========================================
# 8. 功能一：AI寫日記
# ==========================================
elif st.session_state.active_page == PAGE_DIARY:
    top_l, top_r = st.columns([5, 1])
    with top_l:
        st.title("✍️ AI寫日記")
    with top_r:
        st.write("")
        if st.button("← 首頁", key="diary_back_home", use_container_width=True):
            navigate_to(PAGE_HOME)
            st.rerun()

    st.caption(f"使用者：{current_user} ｜ 語氣：{st.session_state.ai_tone}")

    diary_text = st.text_area(
        "今日心情筆記",
        height=210,
        placeholder="今天發生了什麼事？心裡有什麼感覺都可以寫下來...",
    )

    if st.button("送出日記並分析情緒 ✨", type="primary", use_container_width=True):
        if not diary_text.strip():
            st.warning("請先寫下一些心情內容再送出。")
        elif not client:
            st.error("找不到 Gemini API Key，無法進行分析。")
        else:
            with st.spinner("AI 正在分析你的日記與情緒..."):
                try:
                    result = analyze_diary_entry(client, diary_text.strip(), st.session_state.ai_tone)
                    record = {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "content": diary_text.strip(),
                        "emotion": result.primary_emotion,
                        "score": result.sentiment_score,
                        "keywords": result.keywords,
                        "reply": result.empathy_reply,
                    }
                    user_data["entries"].append(record)
                    user_data["last_analysis"] = record
                    user_data["chat_history"].append(
                        {"role": "assistant", "content": f"（針對你剛寫的日記）{result.empathy_reply}"}
                    )
                    st.success("✅ 日記已儲存並完成情緒分析！")
                except Exception as e:
                    st.error(f"分析時發生錯誤：{e}")

    if user_data["last_analysis"]:
        latest = user_data["last_analysis"]
        st.divider()
        st.subheader("最新分析結果")
        m1, m2, m3 = st.columns(3)
        m1.metric("主要情緒", latest["emotion"])
        m2.metric("情緒指數 (-5 ~ +5)", f"{latest['score']:+d}")
        m3.metric("核心關鍵詞", "、".join(latest["keywords"]))
        st.info(f"**AI 回應：**\n\n{latest['reply']}")

        b1, b2 = st.columns(2)
        with b1:
            if st.button("💬 前往 AI對話 深聊", use_container_width=True):
                navigate_to(PAGE_CHAT)
                st.rerun()
        with b2:
            if st.button("📊 前往 數據 查看趨勢", use_container_width=True):
                navigate_to(PAGE_STATS)
                st.rerun()

# ==========================================
# 9. 功能二：AI對話
# ==========================================
elif st.session_state.active_page == PAGE_CHAT:
    top_l, top_m, top_r = st.columns([4, 1, 1])
    with top_l:
        st.title("💬 AI對話")
    with top_m:
        st.write("")
        if st.button("🗑️ 清空對話", use_container_width=True):
            user_data["chat_history"] = []
            st.rerun()
    with top_r:
        st.write("")
        if st.button("← 首頁", key="chat_back_home", use_container_width=True):
            navigate_to(PAGE_HOME)
            st.rerun()

    if user_data["last_analysis"]:
        latest = user_data["last_analysis"]
        with st.expander("📌 目前連結的日記脈絡", expanded=False):
            st.write(f"**時間：** {latest['timestamp']} ｜ **情緒：** {latest['emotion']}（{latest['score']:+d}）")
            st.write(latest["content"])
    else:
        st.info("尚未有日記背景，也可以直接開始對話。")

    if not user_data["chat_history"]:
        with st.chat_message("assistant", avatar="🌿"):
            st.write("嗨！我在這裡。想聊聊今天發生的事，或是延續剛寫的日記心情都可以。")
    else:
        for msg in user_data["chat_history"]:
            avatar = "🧑" if msg["role"] == "user" else "🌿"
            with st.chat_message(msg["role"], avatar=avatar):
                st.write(msg["content"])

    user_prompt = st.chat_input("在這裡輸入你想聊的內容...")
    if user_prompt:
        if not client:
            st.error("找不到 Gemini API Key，無法進行對話。")
        else:
            user_data["chat_history"].append({"role": "user", "content": user_prompt})
            with st.chat_message("user", avatar="🧑"):
                st.write(user_prompt)

            with st.chat_message("assistant", avatar="🌿"):
                with st.spinner("回覆中..."):
                    try:
                        reply_text = generate_chat_reply(
                            client=client,
                            user_msg=user_prompt,
                            chat_history=user_data["chat_history"][:-1],
                            latest_diary=user_data["last_analysis"],
                            tone=st.session_state.ai_tone,
                        )
                        st.write(reply_text)
                        user_data["chat_history"].append({"role": "assistant", "content": reply_text})
                    except Exception as e:
                        st.error(f"對話時發生錯誤：{e}")

# ==========================================
# 10. 功能三：數據（含每日日記回顧）
# ==========================================
elif st.session_state.active_page == PAGE_STATS:
    top_l, top_r = st.columns([5, 1])
    with top_l:
        st.title("📊 數據")
    with top_r:
        st.write("")
        if st.button("← 首頁", key="stats_back_home", use_container_width=True):
            navigate_to(PAGE_HOME)
            st.rerun()

    entries = user_data["entries"]
    if not entries:
        st.info("目前還沒有日記紀錄。你可以先去「AI寫日記」，或點左下角「⚙」→「載入範例」查看圖表與每日回顧。")
    else:
        df = pd.DataFrame(entries)
        df["date_only"] = df["timestamp"].apply(lambda x: str(x).split(" ")[0])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("累計日記篇數", f"{len(df)} 篇")
        c2.metric("平均情緒分數", f"{df['score'].mean():.1f} 分")
        c3.metric("最常出現情緒", df["emotion"].mode()[0])
        c4.metric("最新一次分數", f"{df.iloc[-1]['score']:+d} 分")

        st.divider()

        # 每日日記回顧區：看自己每天寫了什麼
        st.subheader("🗓️ 每日日記回顧")
        available_dates = sorted(df["date_only"].unique(), reverse=True)
        emotion_options = ["全部情緒"] + sorted(df["emotion"].unique().tolist())

        f_col1, f_col2, f_col3 = st.columns([2, 2, 3])
        with f_col1:
            selected_date = st.selectbox("選擇日期", options=available_dates, index=0)
        with f_col2:
            selected_emotion = st.selectbox("篩選情緒", options=emotion_options, index=0)
        with f_col3:
            search_keyword = st.text_input("搜尋日記內容或關鍵詞", placeholder="輸入關鍵字查詢...")

        filtered_entries = []
        for idx, item in enumerate(entries):
            item_date = str(item["timestamp"]).split(" ")[0]
            kw_str = " ".join(item.get("keywords", []))
            match_date = (item_date == selected_date)
            match_emotion = (selected_emotion == "全部情緒") or (item["emotion"] == selected_emotion)
            match_kw = (not search_keyword.strip()) or (
                search_keyword.strip().lower() in item["content"].lower()
                or search_keyword.strip().lower() in kw_str.lower()
            )
            # 若有輸入搜尋字詞，允許跨日期搜尋；未搜尋則看選定日期
            if search_keyword.strip():
                if match_emotion and match_kw:
                    filtered_entries.append((idx, item))
            else:
                if match_date and match_emotion:
                    filtered_entries.append((idx, item))

        if not filtered_entries:
            st.caption("目前條件下沒有符合的日記。")
        else:
            for idx, item in reversed(filtered_entries):
                with st.container(border=True):
                    h_left, h_right = st.columns([4, 1])
                    with h_left:
                        st.markdown(
                            f"**🕒 {item['timestamp']}** ｜ 情緒：**{item['emotion']}**（`{item['score']:+d}`）"
                        )
                        if item.get("keywords"):
                            st.caption("關鍵詞：" + "、".join(item["keywords"]))
                    with h_right:
                        if st.button("帶入對話", key=f"use_entry_chat_{idx}", use_container_width=True):
                            user_data["last_analysis"] = item
                            navigate_to(PAGE_CHAT)
                            st.rerun()

                    st.markdown("**寫下的內容：**")
                    st.write(item["content"])

                    st.markdown("**AI 回應：**")
                    st.info(item["reply"])

        st.divider()

        chart_col1, chart_col2 = st.columns([3, 2])
        with chart_col1:
            st.subheader("📈 情緒分數時間趨勢")
            fig_line = px.line(
                df,
                x="timestamp",
                y="score",
                markers=True,
                text="emotion",
                labels={"timestamp": "記錄時間", "score": "情緒指數 (-5 ~ +5)"},
            )
            fig_line.update_traces(textposition="top center", line=dict(width=3, color="#10B981"), marker=dict(size=9))
            fig_line.update_yaxes(range=[-5.5, 5.5], zeroline=True, zerolinewidth=1, zerolinecolor="gray")
            fig_line.update_layout(height=360, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_line, use_container_width=True)

        with chart_col2:
            st.subheader("🎭 情緒類型分布")
            emotion_counts = df["emotion"].value_counts().reset_index()
            emotion_counts.columns = ["emotion", "count"]
            fig_bar = px.bar(
                emotion_counts,
                x="emotion",
                y="count",
                color="emotion",
                labels={"emotion": "情緒標籤", "count": "次數"},
            )
            fig_bar.update_layout(showlegend=False, height=360, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_bar, use_container_width=True)

        st.divider()

        st.subheader("🗂️ 全部歷史日記明細")
        display_df = df[["timestamp", "emotion", "score", "keywords", "content", "reply"]].copy()
        display_df["keywords"] = display_df["keywords"].apply(lambda x: "、".join(x) if isinstance(x, list) else str(x))
        display_df.columns = ["時間", "主要情緒", "情緒分數", "關鍵詞", "日記內容", "AI 回應"]
        st.dataframe(display_df.iloc[::-1], use_container_width=True, hide_index=True)
