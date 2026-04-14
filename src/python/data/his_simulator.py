#!/usr/bin/env python3
"""
HIS业务数据模拟器
生成模拟HIS数据CSV：科室、住院患者数、平均住院天数、手术量、均次费用
覆盖8-10个科室，12个月数据
"""

import pandas as pd
import numpy as np
from pathlib import Path

# 设置随机种子以保证可复现性
np.random.seed(42)

# 定义科室信息（8-10个科室，覆盖不同类型）
DEPARTMENTS = [
    {"dept_id": "D001", "dept_name": "心内科", "base_patients": 120, "base_cost": 8500, "base_stay": 6.5, "base_surgery": 35},
    {"dept_id": "D002", "dept_name": "神经内科", "base_patients": 100, "base_cost": 9200, "base_stay": 8.2, "base_surgery": 20},
    {"dept_id": "D003", "dept_name": "骨科", "base_patients": 80, "base_cost": 12000, "base_stay": 10.5, "base_surgery": 45},
    {"dept_id": "D004", "dept_name": "普外科", "base_patients": 95, "base_cost": 7800, "base_stay": 7.8, "base_surgery": 55},
    {"dept_id": "D005", "dept_name": "呼吸内科", "base_patients": 110, "base_cost": 6800, "base_stay": 7.2, "base_surgery": 15},
    {"dept_id": "D006", "dept_name": "消化内科", "base_patients": 90, "base_cost": 6200, "base_stay": 6.8, "base_surgery": 25},
    {"dept_id": "D007", "dept_name": "产科", "base_patients": 75, "base_cost": 5500, "base_stay": 5.5, "base_surgery": 60},
    {"dept_id": "D008", "dept_name": "儿科", "base_patients": 130, "base_cost": 3800, "base_stay": 4.5, "base_surgery": 10},
    {"dept_id": "D009", "dept_name": "ICU", "base_patients": 25, "base_cost": 25000, "base_stay": 12.0, "base_surgery": 5},
    {"dept_id": "D010", "dept_name": "肿瘤科", "base_patients": 60, "base_cost": 18000, "base_stay": 9.5, "base_surgery": 12},
]

# 月份（2025年1-12月）
MONTHS = [f"2025-{m:02d}" for m in range(1, 13)]

# 季节性因子（春节期间患者量下降，之后逐渐回升）
SEASONAL_FACTORS = {
    "2025-01": 0.75,  # 春节
    "2025-02": 0.80,  # 春节后
    "2025-03": 1.05,
    "2025-04": 1.00,
    "2025-05": 1.02,
    "2025-06": 0.98,
    "2025-07": 1.08,  # 暑期
    "2025-08": 1.10,  # 暑期
    "2025-09": 1.00,
    "2025-10": 1.05,
    "2025-11": 1.02,
    "2025-12": 1.08,  # 年末
}


def generate_his_data() -> pd.DataFrame:
    """生成HIS月度业务数据"""
    records = []

    for dept in DEPARTMENTS:
        for month in MONTHS:
            seasonal = SEASONAL_FACTORS[month]

            # 患者数量：基础值 * 季节因子 * (1 + 随机波动)
            patient_count = int(dept["base_patients"] * seasonal * np.random.uniform(0.92, 1.08))

            # 平均住院天数：基础值 * (1 + 随机波动)
            avg_stay_days = round(dept["base_stay"] * np.random.uniform(0.94, 1.06), 1)

            # 手术量：基础值 * 季节因子 * (1 + 随机波动)
            surgery_volume = int(dept["base_surgery"] * seasonal * np.random.uniform(0.88, 1.12))

            # 均次费用：基础值 * (1 + 趋势因子 + 随机波动)
            # 年内轻微上涨趋势
            month_num = int(month.split("-")[1])
            trend_factor = 1 + (month_num - 1) * 0.003  # 每月0.3%上涨
            avg_cost_per_case = round(dept["base_cost"] * trend_factor * np.random.uniform(0.96, 1.04), 2)

            records.append({
                "dept_id": dept["dept_id"],
                "dept_name": dept["dept_name"],
                "month": month,
                "patient_count": patient_count,
                "avg_stay_days": avg_stay_days,
                "surgery_volume": surgery_volume,
                "avg_cost_per_case": avg_cost_per_case,
            })

    df = pd.DataFrame(records)

    # 添加汇总列
    df["total_cost"] = round(df["patient_count"] * df["avg_cost_per_case"], 2)

    return df


def main():
    """主函数：生成数据并保存到CSV"""
    # 项目根目录的 data 文件夹
    project_root = Path(__file__).parent.parent.parent.parent
    output_dir = project_root / "data"
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "his_monthly.csv"

    # 生成数据
    df = generate_his_data()

    # 保存到CSV
    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"HIS月度业务数据已生成: {output_path}")
    print(f"数据范围: {df['month'].min()} 至 {df['month'].max()}")
    print(f"科室数量: {df['dept_id'].nunique()}")
    print(f"记录总数: {len(df)}")
    print(f"\n数据预览:")
    print(df.head(15).to_string(index=False))
    print(f"\n... 共 {len(df)} 条记录")


if __name__ == "__main__":
    main()