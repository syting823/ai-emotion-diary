import os
import json
from datetime import datetime
import pandas as pd
import plotly.express as px
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# ==========================================
# 1. 網頁基本設定與 API 初始化
# ==========================================
st.set_page_config(
    page_title="看得見情緒變化的 AI 日記",
    page_icon="🌿",
    layout="wide"
)

def get_api_key():
    # 優先從 Streamlit Cloud Secrets 讀取，若在本機測試則可讀環境變數
    if "GEMINI_API_KEY" in st.secrets:
        return st.secrets["GEMINI_API_KEY"]
    return os.environ.get("GEMINI_API_KEY", "")

API_KEY = get_api_key()
client = genai.Client(api_key=API_KEY) if API_KEY else None

DEFAULT_RECORDS = [
    {
        "date": "12/10 21:30",
        "content": "這週期末報告好多，感覺快做不完了...",
        "emotion": "焦慮",
        "score": -2,
        "reply": "辛苦了，面對多項期末任務一定很有壓力。試著先挑出最急的一件做 20 分鐘，我們一步步來好嗎？"
    },
    {
        "date": "12/11 22:15",
        "content": "跟組員討論完分工，終於有方向了！",
        "emotion": "安心",
        "score": 2,
        "reply": "太好了！找到團隊節奏能減輕不少負擔，今晚可以稍微喘口氣囉。"
    },
    {
        "date": "12/12 20:00",
        "content": "今天天氣很好，去買了喜歡的咖啡，心情平靜。",
        "emotion": "平靜",
        "score": 1,
        "reply": "一杯好咖啡配上好天氣，是很棒的小確幸呢。"
    }
]

if "records" not in st.session_state:
    st.session_state.records = list(DEFAULT_RECORDS)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "last_json" not in st.session_state:
    st.session_state.last_json = "{}"

if "status_msg" not in st.session_state:
    st.session_state.status_msg = "等待輸入日記..."

# ==========================================
# 2. 定義 AI 強制輸出的 JSON 結構
# ==========================================
class DiaryAnalysis(BaseModel):
    emotion: str = Field(description="判斷出的核心情緒詞彙（2~4字，例如：焦慮、平靜、開心、挫折、疲憊）")
    score: int = Field(description="情緒分數，範圍從 -5（極度負面）到 +5（極度正面），0 為平靜中性")
    reply: str = Field(description="給使用者的溫暖回應與小建議（約 50~100 字）")
    is_high_risk: bool = Field(description="若文字中透露自傷、輕生或極度絕望的高風險訊號則為 true，否則為 false")

def build_trend_plot(records):
    df = pd.DataFrame(records)
    fig = px.line(
        df,
        x="date",
        y="score",
        markers=True,
        text="emotion",
        title="情緒變化趨勢圖（-5 負面 ~ +5 正面）",
        labels={"date": "紀錄時間", "score": "情緒分數"}
    )
    fig.update_traces(
        textposition="top center",
        line=dict(color="#52796F", width=3),
        marker=dict(size=10, color="#E07A5F")
    )
    fig.update_yaxes(range=[-5.5, 5.5], zeroline=True, zerolinewidth=1.5, zerolinecolor="#CCCCCC")
    fig.update_layout(plot_bgcolor="#FAF7F2", paper_bgcolor="#FAF7F2", font=dict(size=13))
    return fig

# ==========================================
# 3. 介面標題與說明
# ==========================================
st.title("🌿 看得見情緒變化的 AI 日記")
st.caption("一位溫和、有記憶的日記夥伴 —— 紀錄心情、獲得同理回饋、看見情緒起伏｜本系統為課程專題原型，請勿輸入真實個資或機密內容。")

if not client:
    st.warning("⚠️ 尚未偵測到 `GEMINI_API_KEY`。請在 Streamlit Cloud 的 App settings -> Secrets 中設定 `GEMINI_API_KEY = \"你的金鑰\"`。")

# ==========================================
# 4. 左右雙欄：左側寫日記 / 右側對話回饋
# ==========================================
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.subheader("✍️ 1. 寫下今天的日記")
    tone_style = st.radio(
        "選擇 AI 回饋語氣",
        options=["溫柔陪伴", "理性客觀", "簡短精煉"],
        horizontal=True
    )
    diary_text = st.text_area(
        "今日心情筆記",
        height=150,
        placeholder="今天發生了什麼事？心裡有什麼感覺都可以寫下來..."
    )
    submit_clicked = st.button("送出日記並分析情緒 ✨", type="primary", use_container_width=True)

    if submit_clicked:
        if not client:
            st.error("尚未設定 GEMINI_API_KEY，無法呼叫 AI 分析。")
        elif not diary_text.strip():
            st.info("請先輸入今天的日記內容喔！")
        else:
            tone_instructions = {
                "溫柔陪伴": "請用溫暖、充滿同理心、像摯友般傾聽的語氣回應，給予情感支持與溫和的小建議。",
                "理性客觀": "請用冷靜、客觀、有條理的語氣回應，幫助使用者釐清問題根源並提供具體可行的步驟建議。",
                "簡短精煉": "請用簡潔有力、不囉嗦的語氣回應，控制在 40 字以內，給予一句核心鼓勵。"
            }
            system_prompt = f"""
            你是一位「溫和、有記憶的 AI 日記夥伴」，定位為日常陪伴工具，不做任何醫療診斷。
            {tone_instructions.get(tone_style, tone_instructions["溫柔陪伴"])}
            請分析使用者的日記，回傳情緒標籤、-5 到 +5 的情緒分數、回應內容，並偵測是否有高風險字句。
            """
            with st.spinner("AI 正在溫柔傾聽與分析中..."):
                try:
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=diary_text.strip(),
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            response_mime_type="application/json",
                            response_schema=DiaryAnalysis,
                            temperature=0.7,
                        ),
                    )
                    result = json.loads(response.text)

                    ai_reply = result["reply"]
                    if result.get("is_high_risk", False):
                        ai_reply += "\n\n💛 **暖心提醒**：察覺你現在承受著很大的痛苦。我只是 AI 陪伴夥伴，若覺得快撐不下去，請讓專業人員陪你度過：台灣安心專線 **1925**（24小時免費）、生命線 **1995**。"

                    now_str = datetime.now().strftime("%m/%d %H:%M")
                    st.session_state.records.append({
                        "date": now_str,
                        "content": diary_text.strip(),
                        "emotion": result["emotion"],
                        "score": result["score"],
                        "reply": result["reply"]
                    })

                    st.session_state.chat_history = [
                        {"role": "user", "content": f"【今日日記】\n{diary_text.strip()}"},
                        {"role": "assistant", "content": f"**[情緒偵測：{result['emotion']} ({result['score']:+d}分)]**\n\n{ai_reply}"}
                    ]
                    st.session_state.last_json = json.dumps(result, ensure_ascii=False, indent=2)
                    st.session_state.status_msg = f"✅ 已紀錄！核心情緒：**{result['emotion']}** ｜ 情緒指數：**{result['score']:+d}**"
                except Exception as e:
                    st.error(f"分析時發生錯誤：{str(e)}")

    st.markdown(st.session_state.status_msg)

    with st.expander("查看後端 LLM 回傳 JSON 結構（技術展示用）", expanded=False):
        st.code(st.session_state.last_json, language="json")

with col_right:
    st.subheader("💬 2. AI 溫和回饋與脈絡對話")

    chat_container = st.container(height=300)
    with chat_container:
        if not st.session_state.chat_history:
            st.caption("送出左側日記後，AI 會先給予回應；你也可以在下方繼續追問、補充心情。")
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    followup_msg = st.chat_input("想針對今天的心情繼續聊聊嗎？在這裡輸入...")
    if followup_msg:
        if not client:
            st.error("尚未設定 GEMINI_API_KEY，無法進行對話。")
        else:
            st.session_state.chat_history.append({"role": "user", "content": followup_msg.strip()})

            context_messages = []
            for m in st.session_state.chat_history:
                role = "user" if m["role"] == "user" else "model"
                context_messages.append(types.Content(role=role, parts=[types.Part.from_text(text=m["content"])]))

            system_prompt = f"你是溫和的 AI 日記夥伴，請延續剛才的日記內容與使用者對話，保持「{tone_style}」的語氣，不做醫療診斷。"

            with st.spinner("正在回覆..."):
                try:
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=context_messages,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            temperature=0.7,
                        ),
                    )
                    reply_text = response.text
                except Exception as e:
                    reply_text = f"對話時發生錯誤：{str(e)}"

            st.session_state.chat_history.append({"role": "assistant", "content": reply_text})
            st.rerun()

# ==========================================
# 5. 下方：情緒趨勢折線圖與 JSON 匯出
# ==========================================
st.divider()
st.subheader("📊 3. 情緒趨勢回顧")
st.plotly_chart(build_trend_plot(st.session_state.records), use_container_width=True)

with st.expander("匯出目前階段的 JSON 紀錄", expanded=False):
    st.code(json.dumps(st.session_state.records, ensure_ascii=False, indent=2), language="json")
