def mock_recognize_image(image_type):
    """
    模拟图片识别。
    第一版不接真实 OCR，先返回假数据。
    """

    if image_type == "血压计":
        return {
            "type": "blood_pressure",
            "systolic": 168,
            "diastolic": 102,
            "heart_rate": 92,
            "text": "识别到血压 168/102 mmHg，心率 92 次/分钟。"
        }

    if image_type == "血糖仪":
        return {
            "type": "blood_glucose",
            "value": 12.5,
            "unit": "mmol/L",
            "text": "识别到血糖 12.5 mmol/L。"
        }

    if image_type == "化验单":
        return {
            "type": "lab_report",
            "metrics": {
                "空腹血糖": "7.1 mmol/L",
                "HbA1c": "7.3%",
                "LDL-C": "3.6 mmol/L"
            },
            "text": "识别到空腹血糖、糖化血红蛋白和低密度脂蛋白等指标。"
        }

    if image_type == "体检报告":
        return {
            "type": "lab_report",
            "metrics": {
                "血压": "138/86 mmHg",
                "空腹血糖": "6.8 mmol/L",
                "总胆固醇": "5.8 mmol/L"
            },
            "text": "识别到血压、空腹血糖、总胆固醇等体检指标。"
        }

    if image_type == "药盒照片":
        return {
            "type": "medicine_box",
            "medicine_name": "示例药品",
            "text": "识别到一个药盒图片。当前版本仅做药名记录演示，不提供用药建议。"
        }

    return {
        "type": "unknown",
        "text": "暂未识别出明确内容。"
    }