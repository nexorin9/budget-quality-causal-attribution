#!/usr/bin/env python3
"""
质控数据模拟器
生成模拟质控数据CSV：科室、月份、院感发生率、非计划再入院率、病历质控合格率、抗菌药物使用强度
覆盖8-10个科室，12个月数据
"""

import pandas as pd
import numpy as np
from pathlib import Path

# 设置随机种子以保证可复现性
np.random.seed(42)

# 定义科室信息（与HIS数据对齐）
DEPARTMENTS = [
    {"dept_id": "D001", "dept_name": "心内科"},
    {"dept_id": "D002", "dept_name": "神经内科"},
    {"dept_id": "D003", "dept_name": "骨科"},
    {"dept_id": "D004", "dept_name": "普外科"},
    {"dept_id": "D005", "dept_name": "呼吸内科"},
    {"dept_id": "D006", "dept_name": "消化内科"},
    {"dept_id": "D007", "dept_name": "产科"},
    {"dept_id": "D008", "dept_name": "儿科"},
    {"dept_id": "D009", "dept_name": "ICU"},
    {"dept_id": "D010", "dept_name": "肿瘤科"},
]

# 月份（2025年1-12月）
MONTHS = [f"2025-{m:02d}" for m in range(1, 13)]

# 科室基础质控水平（不同科室有不同基准）
DEPT_BASE_QUALITY = {
    "D001": {"infection_rate": 0.008, "readmission_rate": 0.06, "emr_quality_rate": 0.92, "antibiotic_ddd": 35},
    "D002": {"infection_rate": 0.010, "readmission_rate": 0.07, "emr_quality_rate": 0.90, "antibiotic_ddd": 42},
    "D003": {"infection_rate": 0.012, "readmission_rate": 0.05, "emr_quality_rate": 0.88, "antibiotic_ddd": 55},
    "D004": {"infection_rate": 0.015, "readmission_rate": 0.08, "emr_quality_rate": 0.85, "antibiotic_ddd": 60},
    "D005": {"infection_rate": 0.018, "readmission_rate": 0.09, "emr_quality_rate": 0.87, "antibiotic_ddd": 65},
    "D006": {"infection_rate": 0.009, "readmission_rate": 0.06, "emr_quality_rate": 0.91, "antibiotic_ddd": 45},
    "D007": {"infection_rate": 0.006, "readmission_rate": 0.04, "emr_quality_rate": 0.94, "antibiotic_ddd": 25},
    "D008": {"infection_rate": 0.020, "readmission_rate": 0.10, "emr_quality_rate": 0.82, "antibiotic_ddd": 40},
    "D009": {"infection_rate": 0.035, "readmission_rate": 0.12, "emr_quality_rate": 0.88, "antibiotic_ddd": 80},
    "D010": {"infection_rate": 0.025, "readmission_rate": 0.15, "emr_quality_rate": 0.86, "antibiotic_ddd": 70},
}

# 季节性因子（冬季院感率偏高，暑期抗菌药物使用下降）
SEASONAL_INFECTION = {
    "2025-01": 1.15, "2025-02": 1.10, "2025-03": 1.00, "2025-04": 0.98,
    "2025-05": 0.95, "2025-06": 0.92, "2025-07": 0.88, "2025-08": 0.90,
    "2025-09": 0.95, "2025-10": 1.00, "2025-11": 1.08, "2025-12": 1.18,
}

SEASONAL_ANTIBIOTIC = {
    "2025-01": 1.10, "2025-02": 1.08, "2025-03": 1.00, "2025-04": 0.98,
    "2025-05": 0.95, "2025-06": 0.92, "2025-07": 0.85, "2025-08": 0.87,
    "2025-09": 0.95, "2025-10": 1.02, "2025-11": 1.08, "2025-12": 1.12,
}


def generate_quality_data() -> pd.DataFrame:
    """生成质控月度数据"""
    records = []

    for dept in DEPARTMENTS:
        dept_id = dept["dept_id"]
        base = DEPT_BASE_QUALITY[dept_id]

        for month in MONTHS:
            seasonal_inf = SEASONAL_INFECTION[month]
            seasonal_abi = SEASONAL_ANTIBIOTIC[month]

            # 院感发生率：基础值 * 季节因子 * (1 + 随机波动)
            infection_rate = round(
                base["infection_rate"] * seasonal_inf * np.random.uniform(0.85, 1.15), 4
            )

            # 非计划再入院率：基础值 * (1 + 随机波动)
            readmission_rate = round(
                base["readmission_rate"] * np.random.uniform(0.90, 1.12), 4
            )

            # 病历质控合格率：基础值 * (1 + 随机波动)，波动范围更窄
            emr_quality_rate = round(
                min(0.99, base["emr_quality_rate"] * np.random.uniform(0.97, 1.03)), 4
            )

            # 抗菌药物使用强度(DDD)：基础值 * 季节因子 * (1 + 随机波动)
            antibiotic_ddd = round(
                base["antibiotic_ddd"] * seasonal_abi * np.random.uniform(0.90, 1.10), 1
            )

            records.append({
                "dept_id": dept_id,
                "dept_name": dept["dept_name"],
                "month": month,
                "infection_rate": infection_rate,
                "readmission_rate": readmission_rate,
                "emr_quality_rate": emr_quality_rate,
                "antibiotic_ddd": antibiotic_ddd,
            })

    df = pd.DataFrame(records)

    # 添加质控预警标识（超过阈值为1）
    df["infection_warning"] = (df["infection_rate"] > 0.02).astype(int)
    df["readmission_warning"] = (df["readmission_rate"] > 0.10).astype(int)
    df["emr_quality_warning"] = (df["emr_quality_rate"] < 0.85).astype(int)
    df["antibiotic_warning"] = (df["antibiotic_ddd"] > 60).astype(int)

    return df


def main():
    """主函数：生成数据并保存到CSV"""
    # 项目根目录的 data 文件夹
    project_root = Path(__file__).parent.parent.parent.parent
    output_dir = project_root / "data"
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "quality_monthly.csv"

    # 生成数据
    df = generate_quality_data()

    # 保存到CSV
    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"质控月度数据已生成: {output_path}")
    print(f"数据范围: {df['month'].min()} 至 {df['month'].max()}")
    print(f"科室数量: {df['dept_id'].nunique()}")
    print(f"记录总数: {len(df)}")
    print(f"\n数据预览:")
    print(df.head(15).to_string(index=False))
    print(f"\n... 共 {len(df)} 条记录")


if __name__ == "__main__":
    main()