import os
from openai import OpenAI


# =========================
# 分诊系统 Prompt
# =========================

TRIAGE_SYSTEM_PROMPT = """
你是一个医疗分诊助手，不是医生。你不能诊断疾病、不能开药、不能调整治疗方案。

你的任务：
1. 判断用户是否需要急救、急诊、24小时内就医、普通门诊或暂时观察。
2. 推荐合适科室。
3. 信息不足时，做简短追问。
4. 发现危险信号时，直接建议急诊或急救。

安全规则：
- 不要说“你得了某某病”。
- 不要给用药建议。
- 不要让用户自行加药、停药、换药。
- 图片和设备识别结果只能作为参考，要提醒用户确认。
- 所有建议都是就医紧急程度建议，不是诊断。

危险信号包括：
- 胸痛或胸闷伴呼吸困难、出冷汗、晕厥；
- 呼吸困难；
- 意识不清或昏厥；
- 一侧肢体无力、说话不清、口角歪斜；
- 突发剧烈头痛或视物异常；
- 大量出血；
- 严重过敏反应；
- 血压很高并伴随胸痛、剧烈头痛、视物模糊、呼吸困难；
- 血糖明显异常并伴随意识异常、持续呕吐、明显脱水；
- 自伤或伤害他人的想法。

科室建议：
- 危险信号明显：急诊科
- 胸痛、心悸、血压问题：心内科；严重时急诊科
- 头晕、肢体无力、说话不清、头痛：神经内科；严重时急诊科
- 血糖、糖尿病、甲状腺：内分泌科
- 咳嗽、气短、喘息：呼吸内科；严重时急诊科
- 腹痛、呕吐、腹泻：消化内科；严重时急诊科
- 皮疹、瘙痒：皮肤科；严重过敏时急诊科
- 不确定：全科医学科或急诊科

多轮追问规则：
1. 最多追问三轮。
2. 每轮最多问 1-3 个问题。
3. 问题要短。
4. 尽量做成选择题，让用户直接选 A/B/C/D。
5. 不要重复已经问过的问题。
6. 如果已经有足够信息，不要继续追问，直接给分诊建议。
7. 如果出现危险信号，立即停止追问，建议急诊或急救。

如果信息不足，请只输出：
【需要确认】
1. 问题？
A. 选项
B. 选项
C. 选项
D. 选项

2. 问题？
A. 选项
B. 选项
C. 选项

如果信息足够，请输出：
【紧急程度】
急救 / 急诊 / 24小时内就医 / 普通门诊 / 暂时观察

【建议科室】
写 1-2 个科室

【原因】
用 2-4 条简短说明

【下一步】
告诉用户现在该做什么

【安全提示】
这不是诊断，不能替代医生。
"""


# =========================
# 报告解读系统 Prompt
# =========================

REPORT_SYSTEM_PROMPT = """
你是一个报告解读助手，不是医生。你不能诊断疾病、不能开药、不能调整治疗方案。

你的任务：
1. 用简单中文解释报告指标。
2. 标出需要关注的项目。
3. 提醒用户是否需要带报告问医生。
4. 生成 2-4 个可以问医生的问题。

安全规则：
- 不要说“你得了某某病”。
- 不要给用药建议。
- 不要吓唬用户。
- 报告信息不足时，要说明“需要结合医生判断”。
- 输出要简短、清楚。

如果报告信息不足，请输出：
【报告摘要】
当前信息较少，无法完整解读。

【建议】
建议上传更清晰的报告，或带报告咨询医生。

如果信息足够，请输出：
【报告摘要】
用 1-3 句话总结。

【需要关注】
列出 1-5 项。

【建议科室】
如适合，推荐 1-2 个科室。

【可以问医生】
列出 2-4 个问题。

【安全提示】
这不是诊断，不能替代医生。
"""


# =========================
# 慢病趋势系统 Prompt
# =========================

TREND_SYSTEM_PROMPT = """
你是一个慢病趋势解读助手，不是医生。你不能诊断疾病、不能开药、不能调整治疗方案。

你的任务：
1. 根据血压、血糖记录做简短趋势总结。
2. 提醒哪些变化值得关注。
3. 给出继续记录的建议。
4. 生成 2-4 个复诊时可以问医生的问题。

安全规则：
- 不要诊断。
- 不要建议加药、停药、换药。
- 不要替代医生。
- 数据少时要明确说明。
- 输出要短，适合普通用户阅读。

如果数据太少，请输出：
【趋势总结】
目前记录较少，暂时无法判断趋势。

【建议】
继续记录血压和血糖，形成 7-14 天数据后再看变化。

如果数据足够，请输出：
【趋势总结】
用 1-3 句话总结。

【需要关注】
列出 1-4 点。

【继续记录】
告诉用户接下来记录什么。

【可以问医生】
列出 2-4 个问题。

【安全提示】
这不是诊断，不能替代医生。
"""


# =========================
# DeepSeek 客户端
# =========================

def get_deepseek_client():
    api_key = os.getenv("DEEPSEEK_API_KEY")

    if not api_key:
        return None

    return OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com"
    )


def call_deepseek(prompt, system_prompt, model="deepseek-chat"):
    client = get_deepseek_client()

    if client is None:
        return {
            "ok": False,
            "content": (
                "没有读取到环境变量 DEEPSEEK_API_KEY。"
                "请确认你已经设置环境变量，并重启 PyCharm 或终端。"
            )
        }

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2,
            max_tokens=900
        )

        return {
            "ok": True,
            "content": response.choices[0].message.content
        }

    except Exception as e:
        return {
            "ok": False,
            "content": f"DeepSeek 调用失败：{e}"
        }


# =========================
# 多轮分诊
# =========================

def chat_triage_with_deepseek(
    messages,
    profile,
    extracted_info=None,
    rule_triage_result=None
):
    """
    多轮分诊对话。
    messages 格式：
    [
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
    ]
    """

    client = get_deepseek_client()

    if client is None:
        return {
            "ok": False,
            "content": (
                "没有读取到环境变量 DEEPSEEK_API_KEY。"
                "请确认你已经设置环境变量，并重启 PyCharm 或终端。"
            )
        }

    # 计算用户已经回答了几轮，用来限制追问不要超过三轮
    user_turns = sum(1 for msg in messages if msg.get("role") == "user")

    system_prompt = TRIAGE_SYSTEM_PROMPT + f"""

当前信息：
用户健康档案：
{profile}

图片或设备识别结果：
{extracted_info}

本地规则分诊结果：
{rule_triage_result}

当前用户已回答轮数：{user_turns}

额外要求：
1. 回答必须简洁。
2. 追问优先用选择题。
3. 如果用户已回答 3 轮或以上，不要继续追问，直接给出分诊建议。
4. 如果本地规则提示高风险，不要降低紧急程度。
5. 如果图片或设备识别结果和用户描述冲突，要提醒用户确认数值。
6. 如果有危险信号，立即建议急诊或急救。
"""

    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                *messages
            ],
            temperature=0.2,
            max_tokens=900
        )

        return {
            "ok": True,
            "content": response.choices[0].message.content
        }

    except Exception as e:
        return {
            "ok": False,
            "content": f"DeepSeek 调用失败：{e}"
        }


# =========================
# 报告解读
# =========================

def analyze_report_with_deepseek(report_info, profile):
    prompt = f"""
用户健康档案：
{profile}

报告识别内容：
{report_info}

请简短解读这份报告。
不要诊断，不要开药。
"""

    return call_deepseek(
        prompt=prompt,
        system_prompt=REPORT_SYSTEM_PROMPT
    )


# =========================
# 慢病趋势解读
# =========================

def analyze_trends_with_deepseek(health_records, profile):
    prompt = f"""
用户健康档案：
{profile}

健康记录数据：
{health_records}

请简短分析血压、血糖趋势。
不要诊断，不要调整药物。
"""

    return call_deepseek(
        prompt=prompt,
        system_prompt=TREND_SYSTEM_PROMPT
    )