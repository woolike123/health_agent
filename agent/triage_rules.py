def evaluate_triage(symptoms, systolic=None, diastolic=None, blood_glucose=None):
    """
    简单分诊规则。
    只给就医紧急程度建议，不做诊断、不处方、不替代医生。
    """

    symptoms = symptoms or []
    symptoms_text = " ".join([str(item) for item in symptoms])

    red_flags = []
    reasons = []

    # 红色：立即急救
    if "胸痛" in symptoms_text and "呼吸困难" in symptoms_text:
        red_flags.append("胸痛伴呼吸困难")
        reasons.append("胸痛和呼吸困难同时出现，可能需要紧急医疗评估。")

    if "意识不清" in symptoms_text or "昏厥" in symptoms_text:
        red_flags.append("意识不清或昏厥")
        reasons.append("意识状态异常属于危险信号。")

    if "一侧无力" in symptoms_text or "一侧肢体无力" in symptoms_text or "说话不清" in symptoms_text:
        red_flags.append("一侧肢体无力或说话不清")
        reasons.append("这类症状需要立即排除急症风险。")

    if "严重过敏" in symptoms_text or "大量出血" in symptoms_text or "自伤" in symptoms_text:
        red_flags.append("严重危险信号")
        reasons.append("你提供的信息中包含需要立即处理的危险信号。")

    if red_flags:
        return {
            "level": "红色",
            "title": "立即急救",
            "recommendation": "请立即联系当地急救服务，或前往最近急诊。",
            "reasons": reasons,
            "red_flags": red_flags,
            "disclaimer": "这不是诊断，只是基于当前信息的就医紧急程度建议。"
        }

    # 橙色：尽快急诊 / 尽快就医
    if systolic is not None and diastolic is not None:
        systolic = int(systolic)
        diastolic = int(diastolic)

        if systolic >= 180 or diastolic >= 120:
            return {
                "level": "橙色",
                "title": "尽快急诊",
                "recommendation": "血压明显升高，建议尽快前往急诊或联系医生。",
                "reasons": ["当前血压数值明显偏高，需要排除高血压相关急症风险。"],
                "red_flags": [],
                "disclaimer": "这不是诊断，只是基于当前信息的就医紧急程度建议。"
            }

        if systolic >= 160 or diastolic >= 100:
            if "头晕" in symptoms_text or "胸闷" in symptoms_text or "视物模糊" in symptoms_text or "头痛" in symptoms_text:
                return {
                    "level": "橙色",
                    "title": "尽快就医",
                    "recommendation": "血压偏高并伴随不适，建议今天尽快联系医生或就医。",
                    "reasons": ["血压偏高，并伴随头晕、胸闷、头痛或视物模糊等症状。"],
                    "red_flags": [],
                    "disclaimer": "这不是诊断，只是基于当前信息的就医紧急程度建议。"
                }

    if blood_glucose is not None:
        blood_glucose = float(blood_glucose)

        if blood_glucose >= 13.9:
            return {
                "level": "黄色",
                "title": "24小时内联系医生",
                "recommendation": "血糖明显偏高，建议在24小时内联系医生，并继续观察症状。",
                "reasons": ["当前血糖值偏高，需要结合症状、用药和饮食进一步评估。"],
                "red_flags": [],
                "disclaimer": "这不是诊断，只是基于当前信息的就医紧急程度建议。"
            }

        if blood_glucose <= 3.9:
            return {
                "level": "橙色",
                "title": "尽快处理低血糖风险",
                "recommendation": "血糖偏低，尤其如果伴随出汗、心慌、意识模糊等症状，请尽快联系医生或寻求帮助。",
                "reasons": ["当前血糖值偏低，需要关注低血糖风险。"],
                "red_flags": [],
                "disclaimer": "这不是诊断，也不是用药建议。请按医生或药品说明处理；不确定时联系医生。"
            }

    # 黄色：24小时内联系医生
    if "发热" in symptoms_text or "呕吐" in symptoms_text or "腹痛" in symptoms_text:
        return {
            "level": "黄色",
            "title": "24小时内联系医生",
            "recommendation": "建议在24小时内联系医生，尤其是症状持续、加重或伴随明显不适时。",
            "reasons": ["你描述的症状需要继续观察，并可能需要医生进一步评估。"],
            "red_flags": [],
            "disclaimer": "这不是诊断，只是基于当前信息的就医紧急程度建议。"
        }

    # 蓝色：普通门诊
    if symptoms:
        return {
            "level": "蓝色",
            "title": "普通门诊或继续观察",
            "recommendation": "目前没有识别到明确急救危险信号，可预约普通门诊或继续观察。",
            "reasons": ["当前信息中没有明显急救危险信号。"],
            "red_flags": [],
            "disclaimer": "这不是诊断，只是基于当前信息的就医紧急程度建议。"
        }

    # 绿色：自我观察
    return {
        "level": "绿色",
        "title": "自我观察",
        "recommendation": "目前信息较少，建议继续观察并记录症状变化。",
        "reasons": ["暂未提供明显危险信号。"],
        "red_flags": [],
        "disclaimer": "这不是诊断，只是基于当前信息的就医紧急程度建议。"
    }