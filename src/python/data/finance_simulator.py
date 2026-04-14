#!/usr/bin/env python3
"""
财务预算数据模拟器
生成模拟财务数据CSV：科室、月份、预算分配额、预算执行额、人员成本、材料成本、科室结余/超支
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

# 科室基础财务参数（根据HIS业务量和科室类型设定）
DEPT_BASE_FINANCE = {
    "D001": {"base_budget": 2800000, "base_staff_ratio": 0.45, "base_material_ratio": 0.35},
    "D002": {"base_budget": 2400000, "base_staff_ratio": 0.48, "base_material_ratio": 0.32},
    "D003": {"base_budget": 3200000, "base_staff_ratio": 0.38, "base_material_ratio": 0.42},
    "D004": {"base_budget": 2600000, "base_staff_ratio": 0.40, "base_material_ratio": 0.40},
    "D005": {"base_budget": 2200000, "base_staff_ratio": 0.42, "base_material_ratio": 0.38},
    "D006": {"base_budget": 2000000, "base_staff_ratio": 0.44, "base_material_ratio": 0.36},
    "D007": {"base_budget": 1800000, "base_staff_ratio": 0.50, "base_material_ratio": 0.30},
    "D008": {"base_budget": 1600000, "base_staff_ratio": 0.52, "base_material_ratio": 0.28},
    "D009": {"base_budget": 4500000, "base_staff_ratio": 0.55, "base_material_ratio": 0.30},
    "D010": {"base_budget": 3800000, "base_staff_ratio": 0.42, "base_material_ratio": 0.45},
}

# 季节性因子（年初预算执行较低，年末集中执行）
SEASONAL_EXECUTION = {
    "2025-01": 0.65, "2025-02": 0.60, "2025-03": 0.75, "2025-04": 0.80,
    "2025-05": 0.82, "2025-06": 0.85, "2025-07": 0.78, "2025-08": 0.80,
    "2025-09": 0.88, "2025-10": 0.90, "2025-11": 0.95, "2025-12": 1.05,
}


def generate_finance_data() -> pd.DataFrame:
    """生成财务预算月度数据"""
    records = []

    for dept in DEPARTMENTS:
        dept_id = dept["dept_id"]
        base = DEPT_BASE_FINANCE[dept_id]

        for month in MONTHS:
            seasonal = SEASONAL_EXECUTION[month]

            # 预算分配额：月度基础值（年预算/12），可能有小幅调整
            monthly_budget = base["base_budget"] / 12
            budget_allocated = round(monthly_budget * np.random.uniform(0.98, 1.02), 2)

            # 预算执行额：分配额 * 季节因子 * (1 + 随机波动)
            budget_executed = round(
                budget_allocated * seasonal * np.random.uniform(0.90, 1.10), 2
            )

            # 人员成本：执行额 * 人员成本比例 * (1 + 随机波动)
            staff_ratio = base["base_staff_ratio"] * np.random.uniform(0.96, 1.04)
            staff_cost = round(budget_executed * staff_ratio, 2)

            # 材料成本：执行额 * 材料成本比例 * (1 + 随机波动)
            material_ratio = base["base_material_ratio"] * np.random.uniform(0.94, 1.06)
            material_cost = round(budget_executed * material_ratio, 2)

            # 其他成本：执行额的 10-20%
            other_cost_ratio = np.random.uniform(0.10, 0.20)
            other_cost = round(budget_executed * other_cost_ratio, 2)

            # 科室结余/超支 = 分配额 - 实际执行额
            # 正值表示结余，负值表示超支
            surplus_deficit = round(budget_allocated - budget_executed, 2)

            # 执行率
            execution_rate = round(budget_executed / budget_allocated, 4) if budget_allocated > 0 else 0

            records.append({
                "dept_id": dept_id,
                "dept_name": dept["dept_name"],
                "month": month,
                "budget_allocated": budget_allocated,
                "budget_executed": budget_executed,
                "staff_cost": staff_cost,
                "material_cost": material_cost,
                "other_cost": other_cost,
                "surplus_deficit": surplus_deficit,
                "execution_rate": execution_rate,
            })

    df = pd.DataFrame(records)

    # 添加超支标识
    df["deficit_flag"] = (df["surplus_deficit"] < 0).astype(int)

    return df


def main():
    """主函数：生成数据并保存到CSV"""
    # 项目根目录的 data 文件夹
    project_root = Path(__file__).parent.parent.parent.parent
    output_dir = project_root / "data"
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "finance_monthly.csv"

    # 生成数据
    df = generate_finance_data()

    # 保存到CSV
    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"财务预算月度数据已生成: {output_path}")
    print(f"数据范围: {df['month'].min()} 至 {df['month'].max()}")
    print(f"科室数量: {df['dept_id'].nunique()}")
    print(f"记录总数: {len(df)}")
    print(f"\n数据预览:")
    print(df.head(15).to_string(index=False))
    print(f"\n... 共 {len(df)} 条记录")


if __name__ == "__main__":
    main()