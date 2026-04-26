import json
from pathlib import Path
from datetime import datetime


DATA_FILE = Path("data/health_data.json")


def get_default_data():
    # """如果本地没有数据文件，就创建一份默认数据"""
    return {
        "profile": {
            "name": "测试用户",
            "age": 56,
            "sex": "男",
            "height": 170,
            "weight": 76,
            "conditions": ["高血压", "2型糖尿病"],
            "allergies": [],
            "medications": []
        },
        "blood_pressure_records": [],
        "blood_glucose_records": [],
        "weight_records": [],
        "symptom_records": [],
        "triage_sessions": [],
        "reminders": []
    }


def load_data():
    # """读取 data/health_data.json"""
    if not DATA_FILE.exists():
        data = get_default_data()
        save_data(data)
        return data

    with open(DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def save_data(data):
    # """保存数据到 data/health_data.json"""
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(DATA_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def add_blood_pressure_record(systolic, diastolic, heart_rate=None, symptoms=None):
    # """新增血压记录"""
    data = load_data()

    record = {
        "systolic": int(systolic),
        "diastolic": int(diastolic),
        "heart_rate": int(heart_rate) if heart_rate else None,
        "symptoms": symptoms or [],
        "measured_at": datetime.now().isoformat(timespec="seconds")
    }

    data["blood_pressure_records"].append(record)
    save_data(data)

    return record


def add_blood_glucose_record(value, measurement_type="随机血糖"):
    # """新增血糖记录"""
    data = load_data()

    record = {
        "value": float(value),
        "unit": "mmol/L",
        "measurement_type": measurement_type,
        "measured_at": datetime.now().isoformat(timespec="seconds")
    }

    data["blood_glucose_records"].append(record)
    save_data(data)

    return record


def add_weight_record(weight):
    # """新增体重记录"""
    data = load_data()

    record = {
        "weight": float(weight),
        "measured_at": datetime.now().isoformat(timespec="seconds")
    }

    data["weight_records"].append(record)
    save_data(data)

    return record


def update_profile(profile):
    # """更新健康档案"""
    data = load_data()
    data["profile"] = profile
    save_data(data)
    return profile