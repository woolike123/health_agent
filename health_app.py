from pathlib import Path
from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st

try:
    from streamlit_geolocation import streamlit_geolocation
except Exception:
    streamlit_geolocation = None

from agent.data_store import (
    load_data,
    save_data,
    add_blood_pressure_record,
    add_blood_glucose_record,
    update_profile,
)

from agent.triage_rules import evaluate_triage
from agent.mock_ocr import mock_recognize_image

from agent.deepseek_client import (
    chat_triage_with_deepseek,
    analyze_report_with_deepseek,
    analyze_trends_with_deepseek,
)


# =========================
# 基础配置
# =========================

st.set_page_config(
    page_title="Health Agent",
    page_icon="🩺",
    layout="wide",
)

LOGO_PATH = Path("health_resources/logo.png")


# =========================
# CSS 样式
# =========================

def inject_custom_css():
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #F4FBFA 0%, #F7F9FC 55%, #FFFFFF 100%);
            color: #1F2937;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }

        html, body, [class*="css"] {
            font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif;
        }

        h1 {
            font-size: 2.1rem !important;
            color: #123D4A;
            font-weight: 850 !important;
            letter-spacing: -0.03em;
        }

        h2, h3 {
            color: #143B46;
            font-weight: 750 !important;
        }

        .app-subtitle {
            color: #6B7280;
            font-size: 0.98rem;
            line-height: 1.7;
            margin-top: -0.35rem;
        }

        .hero-card {
            background: rgba(255, 255, 255, 0.90);
            border: 1px solid rgba(30, 130, 120, 0.12);
            border-radius: 28px;
            padding: 24px 26px;
            box-shadow: 0 18px 45px rgba(31, 105, 112, 0.10);
            margin-bottom: 20px;
        }

        .soft-card {
            background: rgba(255, 255, 255, 0.94);
            border: 1px solid rgba(20, 90, 100, 0.10);
            border-radius: 24px;
            padding: 20px 22px;
            box-shadow: 0 12px 34px rgba(17, 78, 88, 0.08);
            margin-bottom: 16px;
        }

        .blue-card {
            background: #F0F8FF;
            border: 1px solid rgba(37, 137, 199, 0.16);
            border-radius: 22px;
            padding: 18px 20px;
            box-shadow: 0 10px 28px rgba(37, 137, 199, 0.08);
            margin-bottom: 16px;
        }

        .emergency-card {
            background: #FFF7ED;
            border: 1px solid rgba(234, 88, 12, 0.24);
            border-radius: 24px;
            padding: 22px;
            color: #7C2D12;
            box-shadow: 0 16px 36px rgba(234, 88, 12, 0.10);
            margin-bottom: 16px;
        }

        .metric-title {
            font-size: 0.92rem;
            color: #6B7280;
            margin-bottom: 8px;
        }

        .metric-value {
            font-size: 1.75rem;
            font-weight: 850;
            color: #123D4A;
            margin-bottom: 4px;
        }

        .metric-note {
            font-size: 0.86rem;
            color: #7C8A92;
        }

        .risk-good {
            background: #EAF8F1;
            color: #176B4D;
            border-radius: 999px;
            padding: 5px 12px;
            font-size: 0.85rem;
            font-weight: 750;
            display: inline-block;
        }

        .risk-watch {
            background: #FFF4D7;
            color: #8A5A00;
            border-radius: 999px;
            padding: 5px 12px;
            font-size: 0.85rem;
            font-weight: 750;
            display: inline-block;
        }

        div.stButton > button {
            border-radius: 16px;
            border: 0;
            background: linear-gradient(135deg, #28B8A8 0%, #2589C7 100%);
            color: white;
            font-weight: 750;
            padding: 0.72rem 1.15rem;
            box-shadow: 0 10px 24px rgba(37, 137, 199, 0.22);
            transition: all 0.18s ease;
        }

        div.stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 14px 30px rgba(37, 137, 199, 0.28);
            color: white;
        }

        div.stButton > button:active {
            transform: translateY(0px) scale(0.99);
        }

        div[data-baseweb="input"] > div,
        div[data-baseweb="textarea"] > div,
        div[data-baseweb="select"] > div {
            border-radius: 16px !important;
            border-color: rgba(20, 90, 100, 0.18) !important;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #EAF8F6 0%, #F8FBFF 100%);
            border-right: 1px solid rgba(20, 90, 100, 0.08);
        }

        section[data-testid="stSidebar"] .stRadio label {
            font-size: 1rem;
        }

        .human-data-card {
            background: rgba(255, 255, 255, 0.94);
            border-radius: 22px;
            padding: 18px 20px;
            border: 1px solid rgba(20, 90, 100, 0.10);
            margin-bottom: 14px;
            line-height: 1.8;
        }

        span[data-baseweb="tag"] {
            background-color: #EAF8F6 !important;
            color: #14545B !important;
            border-radius: 999px !important;
        }

        span[data-baseweb="tag"] span {
            color: #14545B !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# =========================
# 通用函数
# =========================

def show_logo(width=110):
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=width)
    else:
        st.info("未找到 logo：health_resources/logo.png")


def init_session_state():
    if "page" not in st.session_state:
        st.session_state.page = "首页"

    if "triage_messages" not in st.session_state:
        st.session_state.triage_messages = []

    if "triage_context" not in st.session_state:
        st.session_state.triage_context = {}

    if "triage_started" not in st.session_state:
        st.session_state.triage_started = False


def go_to(page_name):
    st.session_state.page = page_name
    st.rerun()


def render_back_button():
    if st.session_state.get("page") != "首页":
        if st.button("<<<"):
            st.session_state.page = "首页"
            st.rerun()


def get_profile():
    data = load_data()
    return data.get("profile", {})


def safe_get_last(records):
    if records and len(records) > 0:
        return records[-1]
    return None


def render_ai_card(title, content):
    safe_content = str(content or "").replace("\n", "<br>")
    st.markdown(
        f"""
        <div class="blue-card">
            <h3>{title}</h3>
            <div>{safe_content}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def save_triage_session(messages, context):
    data = load_data()

    session = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "messages": messages,
        "context": context,
    }

    data.setdefault("triage_sessions", [])
    data["triage_sessions"].append(session)
    save_data(data)


# =========================
# 医院推荐相关
# =========================

def detect_hospital_search_keyword(conversation_text):
    """
    根据分诊对话内容，推荐地图搜索关键词。
    """
    text = conversation_text or ""

    if "胸痛" in text or "胸闷" in text or "心悸" in text:
        return {
            "department": "急诊科 / 心内科",
            "keyword": "胸痛中心 急诊医院",
            "reason": "你提到胸痛、胸闷或心悸，建议优先选择有急诊能力，最好有胸痛中心的医院。"
        }

    if "一侧无力" in text or "说话不清" in text or "口角歪斜" in text or "肢体无力" in text:
        return {
            "department": "急诊科 / 神经内科",
            "keyword": "卒中中心 急诊医院",
            "reason": "你提到肢体无力、说话不清等情况，建议优先选择有卒中中心或神经急诊能力的医院。"
        }

    if "呼吸困难" in text or "喘不上气" in text or "气短" in text:
        return {
            "department": "急诊科 / 呼吸内科",
            "keyword": "综合医院 急诊 呼吸内科",
            "reason": "你提到呼吸困难或气短，建议优先选择综合医院急诊。"
        }

    if "血糖" in text or "糖尿病" in text:
        return {
            "department": "内分泌科 / 急诊科",
            "keyword": "内分泌科 医院",
            "reason": "你提到血糖或糖尿病相关问题，非紧急情况可优先选择内分泌科；明显不适时应选择急诊。"
        }

    if "血压" in text or "高血压" in text or "头晕" in text:
        return {
            "department": "心内科 / 神经内科 / 急诊科",
            "keyword": "心内科 医院",
            "reason": "你提到血压或头晕问题，可优先考虑心内科；如果伴随严重症状，应选择急诊。"
        }

    if "腹痛" in text or "呕吐" in text or "腹泻" in text:
        return {
            "department": "消化内科 / 急诊科",
            "keyword": "消化内科 医院",
            "reason": "你提到腹痛、呕吐或腹泻，非紧急情况可选择消化内科；剧烈或持续加重时应选择急诊。"
        }

    if "皮疹" in text or "瘙痒" in text or "过敏" in text:
        return {
            "department": "皮肤科 / 急诊科",
            "keyword": "皮肤科 医院",
            "reason": "你提到皮疹、瘙痒或过敏相关问题，非紧急情况可选择皮肤科；严重过敏时应选择急诊。"
        }

    return {
        "department": "全科医学科 / 急诊科",
        "keyword": "综合医院 急诊",
        "reason": "目前信息不够明确，建议优先选择综合医院，必要时前往急诊科。"
    }


def render_nearby_hospital_recommendation(conversation_text=None):
    """
    多轮分诊后的附近医院推荐模块。
    """
    st.markdown("### 附近医院推荐")

    recommendation = detect_hospital_search_keyword(conversation_text)

    st.markdown(
        f"""
        <div class="blue-card">
            <h3>推荐就医方向</h3>
            <p><b>{recommendation["department"]}</b></p>
            <p>{recommendation["reason"]}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if streamlit_geolocation is None:
        st.info("定位插件未安装。请运行：pip install streamlit-geolocation")
        return

    location = streamlit_geolocation()

    if not location:
        st.info("请允许浏览器获取定位。获取后会显示附近医院搜索入口。")
        return

    lat = location.get("latitude")
    lon = location.get("longitude")

    if lat is None or lon is None:
        st.info("暂未获取到定位。请检查浏览器是否允许定位权限。")
        return

    st.success(f"已获取当前位置：纬度 {lat:.5f}，经度 {lon:.5f}")

    df = pd.DataFrame(
        [
            {
                "lat": lat,
                "lon": lon,
                "name": "当前位置",
            }
        ]
    )

    st.map(df, latitude="lat", longitude="lon", zoom=13)

    keyword = recommendation["keyword"]

    amap_url = f"https://uri.amap.com/search?keyword={keyword}&center={lon},{lat}"
    baidu_url = f"https://map.baidu.com/search/{keyword}/@{lon},{lat},14z"
    google_url = f"https://www.google.com/maps/search/{keyword}/@{lat},{lon},14z"

    col1, col2, col3 = st.columns(3)

    with col1:
        st.link_button("高德地图搜索", amap_url)

    with col2:
        st.link_button("百度地图搜索", baidu_url)

    with col3:
        st.link_button("Google 地图搜索", google_url)

    st.caption("地图结果由对应地图服务提供。请优先选择距离近、交通方便、具备急诊能力的医院。")


def render_emergency_map(emergency_options=None):
    emergency_options = emergency_options or []

    st.markdown("### 急诊医院推荐")

    if streamlit_geolocation is None:
        st.info("定位插件未安装。请运行：pip install streamlit-geolocation")
        return

    location = streamlit_geolocation()

    if not location:
        st.info("请允许浏览器获取定位。获取后会显示当前位置，并提供附近急诊医院搜索入口。")
        return

    lat = location.get("latitude")
    lon = location.get("longitude")

    if lat is None or lon is None:
        st.info("暂未获取到定位。请检查浏览器是否允许定位权限。")
        return

    st.success(f"已获取当前位置：纬度 {lat:.5f}，经度 {lon:.5f}")

    df = pd.DataFrame(
        [
            {
                "lat": lat,
                "lon": lon,
                "name": "当前位置",
            }
        ]
    )

    st.map(df, latitude="lat", longitude="lon", zoom=13)

    recommended_department = "急诊科"
    search_keyword = "急诊医院"

    emergency_text = " ".join(emergency_options)

    if "胸痛" in emergency_text or "胸闷" in emergency_text:
        recommended_department = "急诊科，优先选择有胸痛中心的医院"
        search_keyword = "胸痛中心 急诊医院"
    elif "一侧肢体无力" in emergency_text or "说话不清" in emergency_text:
        recommended_department = "急诊科，优先选择有卒中中心的医院"
        search_keyword = "卒中中心 急诊医院"
    elif "呼吸困难" in emergency_text:
        recommended_department = "急诊科，优先选择综合医院急诊"
        search_keyword = "综合医院 急诊"
    elif "严重过敏" in emergency_text:
        recommended_department = "急诊科"
        search_keyword = "急诊医院"
    elif "自伤" in emergency_text:
        recommended_department = "急诊科，同时建议联系心理危机干预热线或精神专科急诊"
        search_keyword = "精神科 急诊 医院"

    amap_url = f"https://uri.amap.com/search?keyword={search_keyword}&center={lon},{lat}"
    baidu_url = f"https://map.baidu.com/search/{search_keyword}/@{lon},{lat},14z"
    google_url = f"https://www.google.com/maps/search/{search_keyword}/@{lat},{lon},14z"

    st.markdown(
        f"""
        <div class="blue-card">
            <h3>推荐就医方向</h3>
            <p><b>{recommended_department}</b></p>
            <p>请优先选择距离近、交通方便、具备急诊能力的综合医院。</p>
            <p>如果症状严重，请不要自行开车，建议呼叫急救或请他人陪同。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.link_button("高德地图搜索附近急诊", amap_url)

    with col2:
        st.link_button("百度地图搜索附近急诊", baidu_url)

    with col3:
        st.link_button("Google 地图搜索附近急诊", google_url)


# =========================
# 首页
# =========================

def show_home():
    data = load_data()
    profile = data.get("profile", {})

    bp_records = data.get("blood_pressure_records", [])
    glucose_records = data.get("blood_glucose_records", [])

    last_bp = safe_get_last(bp_records)
    last_glucose = safe_get_last(glucose_records)

    col_logo, col_title = st.columns([1, 5])

    with col_logo:
        show_logo(width=95)

    with col_title:
        st.markdown(
            f"""
            <div class="hero-card">
                <h1>你好，{profile.get('name', '用户')}</h1>
                <div class="app-subtitle">
                    这里是你的慢病管理与分诊助手。它会帮你记录血压、血糖，
                    并在你不舒服时给出就医紧急程度建议。
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### 今日健康概览")

    col1, col2 = st.columns(2)

    with col1:
        if last_bp:
            value = f"{last_bp['systolic']}/{last_bp['diastolic']}"
            note = "最近一次血压记录"
            tag = (
                '<span class="risk-watch">需要关注</span>'
                if last_bp["systolic"] >= 160 or last_bp["diastolic"] >= 100
                else '<span class="risk-good">相对稳定</span>'
            )
        else:
            value = "暂无"
            note = "还没有血压记录"
            tag = '<span class="risk-watch">待记录</span>'

        st.markdown(
            f"""
            <div class="soft-card">
                <div class="metric-title">血压</div>
                <div class="metric-value">{value}</div>
                <div class="metric-note">{note}</div>
                <br>{tag}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        if last_glucose:
            value = f"{last_glucose['value']} mmol/L"
            note = last_glucose.get("measurement_type", "最近血糖")
            tag = (
                '<span class="risk-watch">偏高</span>'
                if float(last_glucose["value"]) >= 13.9
                else '<span class="risk-good">已记录</span>'
            )
        else:
            value = "暂无"
            note = "还没有血糖记录"
            tag = '<span class="risk-watch">待记录</span>'

        st.markdown(
            f"""
            <div class="soft-card">
                <div class="metric-title">血糖</div>
                <div class="metric-value">{value}</div>
                <div class="metric-note">{note}</div>
                <br>{tag}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### 快捷操作")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        if st.button("我不舒服"):
            go_to("分诊助手")

    with c2:
        if st.button("测血压"):
            go_to("健康记录")

    with c3:
        if st.button("测血糖"):
            go_to("健康记录")

    with c4:
        if st.button("看趋势"):
            go_to("趋势分析")


# =========================
# 分诊助手：多轮对话
# =========================

def show_triage():
    render_back_button()

    st.markdown(
        """
        <div class="hero-card">
            <h1>分诊助手</h1>
            <div class="app-subtitle">
                先填写症状和图片信息，再开启多轮分诊对话。系统会根据你的回答持续追问或给出建议。
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("重置本次分诊对话"):
        st.session_state.triage_messages = []
        st.session_state.triage_context = {}
        st.session_state.triage_started = False
        st.rerun()

    st.markdown("### 第一步：急症筛查")

    emergency_options = st.multiselect(
        "你是否有以下情况？",
        [
            "严重胸痛或胸闷",
            "呼吸困难",
            "意识不清或昏厥",
            "一侧肢体无力 / 说话不清",
            "严重过敏反应",
            "大量出血",
            "自伤或伤害他人的想法",
            "都没有",
        ],
    )

    if emergency_options and "都没有" not in emergency_options:
        st.markdown(
            f"""
            <div class="emergency-card">
                <h3>建议立即就医：优先前往急诊科</h3>
                <p>你选择了以下紧急情况：</p>
                <p><b>{", ".join(emergency_options)}</b></p>
                <p>这可能需要紧急医疗评估。请立即联系当地急救服务，或前往最近医院急诊科。</p>
                <p>如果你无法自行前往，请尽快请身边的人协助。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        render_emergency_map(emergency_options)
        return

    st.markdown("### 第二步：描述你的症状")

    symptom_text = st.text_area(
        "请用自己的话描述哪里不舒服",
        placeholder="例如：我今天头晕，有点恶心，这是刚量的血压。",
        height=120,
    )

    symptoms = st.multiselect(
        "选择相关症状",
        [
            "头晕",
            "恶心",
            "胸痛",
            "胸闷",
            "呼吸困难",
            "视物模糊",
            "头痛",
            "乏力",
            "发热",
            "腹痛",
            "呕吐",
        ],
    )

    st.markdown("### 第三步：上传图片，当前为模拟识别")

    image_type = st.selectbox(
        "请选择图片类型",
        ["不上传", "血压计", "血糖仪", "化验单"],
    )

    systolic = None
    diastolic = None
    blood_glucose = None
    extracted_info = {}

    if image_type != "不上传":
        uploaded_file = st.file_uploader(
            "上传图片",
            type=["png", "jpg", "jpeg"],
        )

        if uploaded_file:
            result = mock_recognize_image(image_type)
            extracted_info = result

            st.markdown(
                f"""
                <div class="blue-card">
                    <b>图片识别结果</b><br><br>
                    {result.get("text", "已完成模拟识别")}
                </div>
                """,
                unsafe_allow_html=True,
            )

            if result["type"] == "blood_pressure":
                c1, c2, c3 = st.columns(3)
                with c1:
                    systolic = st.number_input("收缩压", value=int(result["systolic"]))
                with c2:
                    diastolic = st.number_input("舒张压", value=int(result["diastolic"]))
                with c3:
                    st.number_input("心率", value=int(result["heart_rate"]))

            elif result["type"] == "blood_glucose":
                blood_glucose = st.number_input(
                    "血糖值",
                    value=float(result["value"]),
                )

            elif result["type"] == "lab_report":
                st.json(result.get("metrics", {}))

    st.markdown("### 第四步：补充关键问题")

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        has_chest_pain = st.selectbox("是否胸痛？", ["没有", "有", "不确定"])

    with col_b:
        has_breathing_issue = st.selectbox("是否呼吸困难？", ["没有", "有", "不确定"])

    with col_c:
        has_weakness = st.selectbox("是否一侧肢体无力或说话不清？", ["没有", "有", "不确定"])

    extra_symptoms = []
    if has_chest_pain == "有":
        extra_symptoms.append("胸痛")
    if has_breathing_issue == "有":
        extra_symptoms.append("呼吸困难")
    if has_weakness == "有":
        extra_symptoms.append("一侧无力")
        extra_symptoms.append("说话不清")

    st.markdown("### 第五步：多轮分诊对话")

    if not st.session_state.triage_started:
        if st.button("开始多轮分诊"):
            final_symptoms = list(symptoms) + extra_symptoms

            if symptom_text:
                final_symptoms.append(symptom_text)

            rule_triage_result = evaluate_triage(
                symptoms=final_symptoms,
                systolic=systolic,
                diastolic=diastolic,
                blood_glucose=blood_glucose,
            )

            initial_user_message = f"""
我的症状描述：{symptom_text}

我选择的症状：{final_symptoms}

图片或设备识别结果：{extracted_info}

请根据这些信息先判断是否需要追问，或者给出分诊建议。
"""

            st.session_state.triage_context = {
                "symptom_text": symptom_text,
                "symptoms": final_symptoms,
                "extracted_info": extracted_info,
                "rule_triage_result": rule_triage_result,
            }

            st.session_state.triage_messages = [
                {
                    "role": "user",
                    "content": initial_user_message,
                }
            ]

            result = chat_triage_with_deepseek(
                messages=st.session_state.triage_messages,
                profile=get_profile(),
                extracted_info=extracted_info,
                rule_triage_result=rule_triage_result,
            )

            st.session_state.triage_messages.append(
                {
                    "role": "assistant",
                    "content": result.get("content", "暂时无法生成回复。"),
                }
            )

            st.session_state.triage_started = True
            st.rerun()

    if st.session_state.triage_started:
        for msg in st.session_state.triage_messages:
            role = msg.get("role", "assistant")
            content = msg.get("content", "")

            with st.chat_message(role):
                st.write(content)

        user_reply = st.chat_input("继续回答问题，或补充新的症状信息")

        if user_reply:
            st.session_state.triage_messages.append(
                {
                    "role": "user",
                    "content": user_reply,
                }
            )

            context = st.session_state.triage_context

            result = chat_triage_with_deepseek(
                messages=st.session_state.triage_messages,
                profile=get_profile(),
                extracted_info=context.get("extracted_info", {}),
                rule_triage_result=context.get("rule_triage_result", {}),
            )

            st.session_state.triage_messages.append(
                {
                    "role": "assistant",
                    "content": result.get("content", "暂时无法生成回复。"),
                }
            )

            st.rerun()

        if st.button("保存本次分诊对话"):
            save_triage_session(
                messages=st.session_state.triage_messages,
                context=st.session_state.triage_context,
            )
            st.success("已保存本次分诊对话。")

        conversation_text = "\n".join(
            [
                msg.get("content", "")
                for msg in st.session_state.triage_messages
            ]
        )

        with st.expander("需要就医？查看附近医院推荐"):
            render_nearby_hospital_recommendation(conversation_text)


# =========================
# 健康记录
# =========================

def show_records():
    render_back_button()

    st.markdown(
        """
        <div class="hero-card">
            <h1>健康记录</h1>
            <div class="app-subtitle">
                记录血压和血糖。保存后会自动更新趋势图和本地数据。
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2 = st.tabs(["血压", "血糖"])

    with tab1:
        st.subheader("新增血压记录")

        col1, col2, col3 = st.columns(3)

        with col1:
            systolic = st.number_input("收缩压", min_value=60, max_value=260, value=130)

        with col2:
            diastolic = st.number_input("舒张压", min_value=40, max_value=160, value=80)

        with col3:
            heart_rate = st.number_input("心率", min_value=30, max_value=200, value=75)

        symptoms = st.multiselect(
            "相关症状",
            ["无", "头晕", "胸闷", "头痛", "气短", "视物模糊"],
        )

        if st.button("保存血压记录"):
            add_blood_pressure_record(systolic, diastolic, heart_rate, symptoms)
            st.success("血压记录已保存。")

    with tab2:
        st.subheader("新增血糖记录")

        value = st.number_input(
            "血糖值 mmol/L",
            min_value=1.0,
            max_value=40.0,
            value=6.5,
        )

        measurement_type = st.selectbox(
            "测量类型",
            ["空腹血糖", "餐后2小时血糖", "睡前血糖", "随机血糖"],
        )

        if st.button("保存血糖记录"):
            add_blood_glucose_record(value, measurement_type)
            st.success("血糖记录已保存。")


# =========================
# 趋势分析
# =========================

def show_trends():
    render_back_button()

    st.markdown(
        """
        <div class="hero-card">
            <h1>慢病管理与健康趋势</h1>
            <div class="app-subtitle">
                查看血压和血糖变化，也可以帮你生成复诊摘要。
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    data = load_data()
    profile = data.get("profile", {})

    bp_records = data.get("blood_pressure_records", [])
    glucose_records = data.get("blood_glucose_records", [])

    if st.button("解读慢病趋势"):
        health_records = {
            "blood_pressure_records": bp_records,
            "blood_glucose_records": glucose_records,
        }

        result = analyze_trends_with_deepseek(
            health_records=health_records,
            profile=profile,
        )

        if result.get("ok"):
            render_ai_card("慢病趋势解读", result.get("content", ""))
        else:
            st.info(result.get("content", "暂时无法生成趋势解读。"))

    if bp_records:
        st.markdown("### 血压趋势")
        df_bp = pd.DataFrame(bp_records)
        df_bp["measured_at"] = pd.to_datetime(df_bp["measured_at"])
        df_bp = df_bp.sort_values("measured_at")

        fig = px.line(
            df_bp,
            x="measured_at",
            y=["systolic", "diastolic"],
            markers=True,
            labels={
                "measured_at": "时间",
                "value": "血压",
                "variable": "类型",
            },
        )

        fig.update_layout(
            height=420,
            margin=dict(l=20, r=20, t=40, b=20),
            legend_title_text="指标",
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("暂无血压记录。")

    if glucose_records:
        st.markdown("### 血糖趋势")
        df_glucose = pd.DataFrame(glucose_records)
        df_glucose["measured_at"] = pd.to_datetime(df_glucose["measured_at"])
        df_glucose = df_glucose.sort_values("measured_at")

        fig = px.line(
            df_glucose,
            x="measured_at",
            y="value",
            markers=True,
            labels={
                "measured_at": "时间",
                "value": "血糖 mmol/L",
            },
        )

        fig.update_layout(
            height=420,
            margin=dict(l=20, r=20, t=40, b=20),
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("暂无血糖记录。")


# =========================
# 报告解读
# =========================

def show_reports():
    render_back_button()

    st.markdown(
        """
        <div class="hero-card">
            <h1>报告解读</h1>
            <div class="app-subtitle">
                上传报告，这里可为您解读。
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    report_type = st.selectbox("请选择报告类型", ["化验单", "体检报告", "药盒照片"])
    uploaded_file = st.file_uploader("上传图片或 PDF", type=["png", "jpg", "jpeg", "pdf"])

    if uploaded_file:
        result = mock_recognize_image(report_type if report_type != "体检报告" else "化验单")
        metrics = result.get("metrics", {})

        st.markdown(
            """
            <div class="blue-card">
                <b>已完成模拟识别</b><br>
                我帮你提取了一些可能需要关注的指标。请注意：这不是诊断。
            </div>
            """,
            unsafe_allow_html=True,
        )

        if metrics:
            st.markdown("### 识别到的指标")
            for key, value in metrics.items():
                st.markdown(
                    f"""
                    <div class="soft-card">
                        <b>{key}</b><br>
                        {value}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if st.button("分析报告"):
            ai_result = analyze_report_with_deepseek(
                report_info=metrics,
                profile=get_profile(),
            )

            if ai_result.get("ok"):
                render_ai_card("报告解读", ai_result.get("content", ""))
            else:
                st.info(ai_result.get("content", "暂时无法生成报告解读。"))


# =========================
# 健康档案
# =========================

def show_profile():
    render_back_button()

    st.markdown(
        """
        <div class="hero-card">
            <h1>我的健康档案</h1>
            <div class="app-subtitle">
                这些信息会帮助系统给出更贴合你的提醒。你可以随时修改。
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    data = load_data()
    profile = data.get("profile", {})

    name = st.text_input("姓名", value=profile.get("name", "测试用户"))
    age = st.number_input("年龄", min_value=0, max_value=120, value=int(profile.get("age", 56)))

    sex_options = ["男", "女", "其他"]
    current_sex = profile.get("sex", "男")
    sex_index = sex_options.index(current_sex) if current_sex in sex_options else 0
    sex = st.selectbox("性别", sex_options, index=sex_index)

    col1, col2 = st.columns(2)

    with col1:
        height = st.number_input(
            "身高 cm",
            min_value=50,
            max_value=230,
            value=int(profile.get("height", 170)),
        )

    with col2:
        weight = st.number_input(
            "体重 kg",
            min_value=20.0,
            max_value=250.0,
            value=float(profile.get("weight", 76)),
        )

    conditions_text = st.text_input(
        "慢病，用逗号分隔",
        value=",".join(profile.get("conditions", [])),
    )

    allergies_text = st.text_input(
        "过敏史，用逗号分隔",
        value=",".join(profile.get("allergies", [])),
    )

    medications_text = st.text_area(
        "长期用药，可简单填写",
        value=", ".join(profile.get("medications", [])),
        placeholder="例如：二甲双胍 500mg 每日2次，氨氯地平 5mg 每日1次",
    )

    if st.button("保存健康档案"):
        new_profile = {
            "name": name,
            "age": int(age),
            "sex": sex,
            "height": int(height),
            "weight": float(weight),
            "conditions": [item.strip() for item in conditions_text.split(",") if item.strip()],
            "allergies": [item.strip() for item in allergies_text.split(",") if item.strip()],
            "medications": [item.strip() for item in medications_text.split(",") if item.strip()],
        }

        update_profile(new_profile)
        st.success("健康档案已保存。")


# =========================
# 本地数据
# =========================

def show_human_data():
    render_back_button()

    st.markdown(
        """
        <div class="hero-card">
            <h1>本地数据</h1>
            <div class="app-subtitle">
                每条数据都可以修改或删除。
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    data = load_data()

    st.markdown("### 血压记录")

    bp_records = data.get("blood_pressure_records", [])

    if bp_records:
        for index, record in enumerate(bp_records):
            with st.expander(f"血压记录 {index + 1}：{record.get('measured_at', '')}"):
                new_systolic = st.number_input(
                    "收缩压",
                    value=int(record.get("systolic", 120)),
                    key=f"bp_systolic_{index}",
                )
                new_diastolic = st.number_input(
                    "舒张压",
                    value=int(record.get("diastolic", 80)),
                    key=f"bp_diastolic_{index}",
                )
                new_heart_rate = st.number_input(
                    "心率",
                    value=int(record.get("heart_rate", 75) or 75),
                    key=f"bp_hr_{index}",
                )

                col1, col2 = st.columns(2)

                with col1:
                    if st.button("保存修改", key=f"save_bp_{index}"):
                        data["blood_pressure_records"][index]["systolic"] = int(new_systolic)
                        data["blood_pressure_records"][index]["diastolic"] = int(new_diastolic)
                        data["blood_pressure_records"][index]["heart_rate"] = int(new_heart_rate)
                        save_data(data)
                        st.success("已修改血压记录。")
                        st.rerun()

                with col2:
                    if st.button("删除这条", key=f"delete_bp_{index}"):
                        data["blood_pressure_records"].pop(index)
                        save_data(data)
                        st.success("已删除血压记录。")
                        st.rerun()
    else:
        st.info("暂无血压记录。")

    st.markdown("### 血糖记录")

    glucose_records = data.get("blood_glucose_records", [])

    if glucose_records:
        for index, record in enumerate(glucose_records):
            with st.expander(f"血糖记录 {index + 1}：{record.get('measured_at', '')}"):
                new_value = st.number_input(
                    "血糖值",
                    value=float(record.get("value", 6.5)),
                    key=f"glucose_value_{index}",
                )

                measurement_options = ["空腹血糖", "餐后2小时血糖", "睡前血糖", "随机血糖"]
                current_type = record.get("measurement_type", "随机血糖")
                current_index = measurement_options.index(current_type) if current_type in measurement_options else 3

                new_type = st.selectbox(
                    "测量类型",
                    measurement_options,
                    index=current_index,
                    key=f"glucose_type_{index}",
                )

                col1, col2 = st.columns(2)

                with col1:
                    if st.button("保存修改", key=f"save_glucose_{index}"):
                        data["blood_glucose_records"][index]["value"] = float(new_value)
                        data["blood_glucose_records"][index]["measurement_type"] = new_type
                        save_data(data)
                        st.success("已修改血糖记录。")
                        st.rerun()

                with col2:
                    if st.button("删除这条", key=f"delete_glucose_{index}"):
                        data["blood_glucose_records"].pop(index)
                        save_data(data)
                        st.success("已删除血糖记录。")
                        st.rerun()
    else:
        st.info("暂无血糖记录。")

    st.markdown("### 分诊记录")

    triage_sessions = data.get("triage_sessions", [])

    if triage_sessions:
        for index, session in enumerate(triage_sessions):
            with st.expander(f"分诊记录 {index + 1}：{session.get('created_at', '')}"):
                messages = session.get("messages", [])

                st.write("对话内容：")
                for msg in messages:
                    role = "用户" if msg.get("role") == "user" else "助手"
                    st.write(f"{role}：{msg.get('content', '')}")

                col1, col2 = st.columns(2)

                with col1:
                    if st.button("保留记录", key=f"keep_triage_{index}"):
                        st.success("已保留。")

                with col2:
                    if st.button("删除这条", key=f"delete_triage_{index}"):
                        data["triage_sessions"].pop(index)
                        save_data(data)
                        st.success("已删除分诊记录。")
                        st.rerun()
    else:
        st.info("暂无分诊记录。")


# =========================
# 主函数
# =========================

def main():
    inject_custom_css()
    init_session_state()

    pages = [
        "首页",
        "分诊助手",
        "健康记录",
        "趋势分析",
        "报告解读",
        "我的健康档案",
        "本地数据",
    ]

    with st.sidebar:
        show_logo(width=130)
        st.markdown("### Health Agent")
        st.caption("慢病管理 · 风险分诊 · 健康记录")

        selected_page = st.radio(
            "功能导航",
            pages,
            index=pages.index(st.session_state.page) if st.session_state.page in pages else 0,
        )

        st.session_state.page = selected_page

        st.markdown("---")
        st.caption("安全提示：本工具不做诊断、不处方、不替代医生。")

    page = st.session_state.page

    if page == "首页":
        show_home()
    elif page == "分诊助手":
        show_triage()
    elif page == "健康记录":
        show_records()
    elif page == "趋势分析":
        show_trends()
    elif page == "报告解读":
        show_reports()
    elif page == "我的健康档案":
        show_profile()
    elif page == "本地数据":
        show_human_data()


if __name__ == "__main__":
    main()