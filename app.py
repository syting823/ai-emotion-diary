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

# ==========================================
# 5. 左側工具欄（左上網站標題 + 導覽 + 登入設定）
# ==========================================
with st.sidebar:
    # 左上角網站標題
    st.markdown('<div class="sidebar-brand">🌿 看得見情緒變化的 AI 日記</div>', unsafe_allow_html=True)
    st.caption("溫和、有記憶的個人情緒陪伴空間")
    st.divider()

    # 頁面切換選單（三畫面分開）
    st.subheader("📌 功能導覽")
    page_options = ["✍️ 寫下日記", "💬 AI 脈絡對話", "📊 情緒數據與歷史"]
    selected_page = st.radio(
        "選擇畫面",
        options=page_options,
        index=page_options.index(st.session_state.active_page),
        label_visibility="collapsed",
    )
    st.session_state.active_page = selected_page

    st.divider()

    # AI 回饋語氣全域設定
    st.subheader("🎛️ 夥伴設定")
    st.session_state.ai_tone = st.selectbox(
        "AI 回饋語氣",
        options=["溫柔陪伴", "理性客觀", "簡短精煉"],
        index=["溫柔陪伴", "理性客觀", "簡短精煉"].index(st.session_state.ai_tone),
    )

    st.divider()

    # 登入設定區塊
    st.subheader("🔐 帳號登入設定")
    if st.session_state.current_user:
        user = st.session_state.current_user
        st.success(f"目前登入：**{user}**")
        col_demo, col_logout = st.columns(2)
        with col_demo:
            if st.button("載入範例", use_container_width=True, help="載入 4 筆示範日記方便檢視圖表"):
                load_demo_data(user)
                st.rerun()
        with col_logout:
            if st.button("登出帳號", use_container_width=True):
                st.session_state.current_user = None
                st.rerun()
    else:
        with st.form("sidebar_login_form", clear_on_submit=False):
            input_user = st.text_input("使用者名稱 / 學號", placeholder="例如：syting823")
            input_pwd = st.text_input("密碼", type="password", placeholder="請輸入密碼")
            login_submitted = st.form_submit_button("登入日記空間", use_container_width=True, type="primary")
            if login_submitted:
                if input_user.strip():
                    clean_user = input_user.strip()
                    st.session_state.current_user = clean_user
                    init_user_space(clean_user)
                    st.rerun()
                else:
                    st.warning("請輸入使用者名稱")

        if st.button("🚀 訪客快速體驗（免密碼）", use_container_width=True):
            st.session_state.current_user = "訪客體驗帳號"
            init_user_space("訪客體驗帳號")
            st.rerun()

# ==========================================
# 6. 主畫面權限檢查（未登入提示）
# ==========================================
client = get_gemini_client()

if not client:
    st.warning("⚠️ 尚未偵測到 `GEMINI_API_KEY`。請在 Streamlit Cloud 的 Settings → Secrets 中設定 `GEMINI_API_KEY = \"你的金鑰\"`。")

if not st.session_state.current_user:
    st.title("🌿 歡迎來到「看得見情緒變化的 AI 日記」")
    st.info("👈 請先從左側工具欄的 **「🔐 帳號登入設定」** 登入你的個人帳號，或點擊 **「訪客快速體驗」** 開始使用。")
    st.markdown(
        """
        ### 系統三大獨立功能區
        * **✍️ 寫下日記**：記錄每天發生的事與心情，由 Gemini AI 即時分析情緒分數、關鍵詞與給予溫暖回饋。
        * **💬 AI 脈絡對話**：AI 會記住你剛寫下的日記脈絡，隨時陪你深入聊聊心事、梳理壓力。
        * **📊 情緒數據與歷史**：將每天的情緒分數轉化為視覺化折線圖與統計數據，看見自己的情緒變化軌跡。
        """
    )
    st.stop()

# 取得目前登入使用者的專屬資料空間
current_user = st.session_state.current_user
init_user_space(current_user)
user_data = st.session_state.user_db[current_user]

# ==========================================
# 畫面一：✍️ 寫下日記
# ==========================================
if st.session_state.active_page == "✍️ 寫下日記":
    st.title("✍️ 寫下今天的日記")
    st.caption(f"目前記錄者：{current_user} ｜ 目前語氣模式：{st.session_state.ai_tone} ｜ 本系統為課程專題原型，請勿輸入真實個資或機密內容")

    diary_text = st.text_area(
        "今日心情筆記",
        height=220,
        placeholder="今天發生了什麼事？心裡有什麼感覺都可以寫下來...",
    )

    col_btn1, col_btn2 = st.columns([2, 1])
    with col_btn1:
        submit_diary = st.button("送出日記並分析情緒 ✨", type="primary", use_container_width=True)

    if submit_diary:
        if not diary_text.strip():
            st.warning("請先寫下一些心情內容再送出喔！")
        elif not client:
            st.error("找不到 Gemini API Key，無法進行分析。")
        else:
            with st.spinner("AI 正在細心閱讀你的日記並感受情緒脈絡..."):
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
                    # 自動將 AI 的初步回應加入對話記憶，方便切換到對話頁無縫接續
                    user_data["chat_history"].append(
                        {"role": "assistant", "content": f"（針對你剛寫的日記）{result.empathy_reply}"}
                    )
                    st.success("✅ 日記已成功儲存並完成情緒分析！")
                except Exception as e:
                    st.error(f"分析時發生錯誤：{e}")

    # 顯示最新一次分析結果卡片
    if user_data["last_analysis"]:
        latest = user_data["last_analysis"]
        st.divider()
        st.subheader("💡 最新一篇日記分析結果")
        m1, m2, m3 = st.columns(3)
        m1.metric("辨識主要情緒", latest["emotion"])
        m2.metric("情緒指數 (-5 ~ +5)", f"{latest['score']:+d}")
        m3.metric("核心關鍵詞", "、".join(latest["keywords"]))

        st.info(f"**🌿 AI 夥伴的回應：**\n\n{latest['reply']}")
        st.caption("💡 想針對這篇日記繼續深聊？請點擊左側工具欄的 **「💬 AI 脈絡對話」**。")

# ==========================================
# 畫面二：💬 AI 脈絡對話
# ==========================================
elif st.session_state.active_page == "💬 AI 脈絡對話":
    header_col1, header_col2 = st.columns([4, 1])
    with header_col1:
        st.title("💬 AI 溫和回饋與脈絡對話")
    with header_col2:
        st.write("")
        if st.button("🗑️ 清空對話紀錄", use_container_width=True):
            user_data["chat_history"] = []
            st.rerun()

    if user_data["last_analysis"]:
        latest = user_data["last_analysis"]
        with st.expander("📌 目前連結的日記背景（AI 已記住這段脈絡）", expanded=False):
            st.write(f"**記錄時間：** {latest['timestamp']} ｜ **情緒：** {latest['emotion']}（{latest['score']:+d}）")
            st.write(f"**日記內容：** {latest['content']}")
    else:
        st.info("你還沒寫下第一篇日記，不過現在也可以直接跟 AI 聊聊今天的心情！")

    # 顯示歷史對話氣泡
    if not user_data["chat_history"]:
        with st.chat_message("assistant", avatar="🌿"):
            st.write("嗨！我在這裡。無論是剛寫完日記想補充細節，或是單純想找人聊聊今天發生的事，都可以直接告訴我。")
    else:
        for msg in user_data["chat_history"]:
            avatar = "🧑" if msg["role"] == "user" else "🌿"
            with st.chat_message(msg["role"], avatar=avatar):
                st.write(msg["content"])

    # 底部對話輸入框
    user_prompt = st.chat_input("想針對今天的心情繼續聊聊嗎？在這裡輸入...")
    if user_prompt:
        if not client:
            st.error("找不到 Gemini API Key，無法進行對話。")
        else:
            user_data["chat_history"].append({"role": "user", "content": user_prompt})
            with st.chat_message("user", avatar="🧑"):
                st.write(user_prompt)

            with st.chat_message("assistant", avatar="🌿"):
                with st.spinner("思考與傾聽中..."):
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
# 畫面三：📊 情緒數據與歷史
# ==========================================
elif st.session_state.active_page == "📊 情緒數據與歷史":
    st.title("📊 情緒變化數據與歷史紀錄")
    st.caption(f"目前檢視帳號：{current_user}")

    entries = user_data["entries"]
    if not entries:
        st.info("目前還沒有任何日記數據喔！你可以先到 **「✍️ 寫下日記」** 新增一篇，或點左側工具欄的 **「載入範例」** 預覽圖表效果。")
    else:
        df = pd.DataFrame(entries)

        # 頂部統計指標卡片
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("累計日記篇數", f"{len(df)} 篇")
        c2.metric("平均情緒分數", f"{df['score'].mean():.1f} 分")
        c3.metric("最常出現情緒", df["emotion"].mode()[0])
        c4.metric("最新一次分數", f"{df.iloc[-1]['score']:+d} 分")

        st.divider()

        # 情緒變化折線圖 + 情緒分布長條圖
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

        # 歷史日記清單表格
        st.subheader("🗂️ 歷史日記明細")
        display_df = df[["timestamp", "emotion", "score", "keywords", "content", "reply"]].copy()
        display_df["keywords"] = display_df["keywords"].apply(lambda x: "、".join(x) if isinstance(x, list) else str(x))
        display_df.columns = ["時間", "主要情緒", "情緒分數", "關鍵詞", "日記內容", "AI 回應"]
        st.dataframe(display_df.iloc[::-1], use_container_width=True, hide_index=True)
