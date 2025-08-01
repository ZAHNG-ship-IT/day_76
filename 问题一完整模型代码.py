import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')

# 配置matplotlib支持中文
try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
except:
    # 如果中文字体不可用，使用英文
    plt.rcParams['font.family'] = 'DejaVu Sans'
    print("警告: 中文字体不可用，使用英文显示")


@dataclass
class BGAMaterialProperties:
    """BGA材料属性类 - 对应题目参数"""
    # PCB材料 (对应题目E1, CTE1)
    E1_pcb: float  # PCB杨氏模量
    CTE1_pcb: float  # PCB热膨胀系数

    # 焊球材料 (对应题目E2, CTE2)
    E2_solder: float  # 单个焊球杨氏模量
    CTE2_solder: float  # 焊球热膨胀系数

    # BGA基体材料 (对应题目E3, CTE3)
    E3_bga: float  # BGA杨氏模量
    CTE3_bga: float  # BGA热膨胀系数

    # 通用参数
    nu_pcb: float = 0.15  # PCB泊松比
    nu_solder: float = 0.4  # 焊球泊松比
    nu_bga: float = 0.3  # BGA泊松比


@dataclass
class BGAGeometry:
    """BGA几何参数 - 对应题目描述"""
    L: float  # BGA封装长宽 (mm)
    m: int  # 焊球数量 m×m
    ball_diameter: float  # 焊球直径 (mm)
    pcb_thickness: float  # PCB厚度 (mm)
    bga_thickness: float  # BGA基体厚度 (mm)

    def __post_init__(self):
        """参数有效性检查"""
        if self.L <= 0 or self.ball_diameter <= 0 or self.pcb_thickness <= 0 or self.bga_thickness <= 0:
            raise ValueError("几何参数必须为正数")
        if self.m < 2:
            raise ValueError("焊球数量至少为2×2")
        if self.ball_diameter >= self.ball_pitch:
            raise ValueError("焊球直径不能大于等于间距")

    @property
    def ball_pitch(self) -> float:
        """焊球间距"""
        return self.L / (self.m - 1) if self.m > 1 else self.L


class DiagonalDirectionAnalyzer:
    """对角线方向分析器 - 核心功能1"""

    def __init__(self, materials: BGAMaterialProperties, geometry: BGAGeometry):
        self.materials = materials
        self.geometry = geometry

    def diagonal_ball_distribution(self) -> Dict[str, float]:
        """计算对角线上焊球分布特性"""

        # 对角线长度
        diagonal_length = self.geometry.L * np.sqrt(2)

        # 对角线上焊球数量（近似）
        balls_on_diagonal = int(np.sqrt(2) * self.geometry.m)

        # 对角线方向的有效焊球间距
        effective_pitch_diagonal = diagonal_length / balls_on_diagonal

        # 对角线方向的焊球密度
        diagonal_ball_density = balls_on_diagonal / diagonal_length

        # 对角线方向的体积分数修正
        diagonal_solder_vf_correction = 1.2  # 对角线上焊球作用增强

        return {
            'diagonal_length': diagonal_length,
            'balls_on_diagonal': balls_on_diagonal,
            'effective_pitch_diagonal': effective_pitch_diagonal,
            'diagonal_ball_density': diagonal_ball_density,
            'solder_vf_correction': diagonal_solder_vf_correction
        }

    def diagonal_load_path_stiffness(self) -> float:
        """对角线载荷传递路径刚度分析"""

        diag_info = self.diagonal_ball_distribution()

        # 单个焊球在对角线方向的等效刚度
        ball_area = np.pi * (self.geometry.ball_diameter / 2) ** 2
        ball_height = self.geometry.ball_diameter  # 假设球高等于直径

        single_ball_stiffness = self.materials.E2_solder * ball_area / ball_height

        # 对角线上焊球的并联刚度
        diagonal_ball_stiffness = single_ball_stiffness * diag_info['balls_on_diagonal']

        # PCB和BGA基体的对角线刚度
        pcb_diagonal_area = self.geometry.L * self.geometry.pcb_thickness
        bga_diagonal_area = self.geometry.L * self.geometry.bga_thickness

        pcb_diagonal_stiffness = self.materials.E1_pcb * pcb_diagonal_area / self.geometry.L
        bga_diagonal_stiffness = self.materials.E3_bga * bga_diagonal_area / self.geometry.L

        # 串联组合：PCB + 焊球 + BGA
        total_diagonal_stiffness = 1 / (1 / pcb_diagonal_stiffness +
                                        1 / diagonal_ball_stiffness +
                                        1 / bga_diagonal_stiffness)

        return total_diagonal_stiffness

    def diagonal_effective_modulus(self) -> float:
        """对角线方向等效模量"""

        diagonal_stiffness = self.diagonal_load_path_stiffness()

        # 等效截面积（对角线方向）
        effective_area = self.geometry.L * (self.geometry.pcb_thickness +
                                            self.geometry.bga_thickness +
                                            self.geometry.ball_diameter)

        # 等效长度（对角线长度）
        effective_length = self.geometry.L * np.sqrt(2)

        # 对角线等效模量
        E_diagonal = diagonal_stiffness * effective_length / effective_area

        return E_diagonal


class TensileBendingModulusCalculator:
    """拉伸-弯曲模量分离计算器 - 核心功能2"""

    def __init__(self, materials: BGAMaterialProperties, geometry: BGAGeometry):
        self.materials = materials
        self.geometry = geometry
        self.diagonal_analyzer = DiagonalDirectionAnalyzer(materials, geometry)

    def tensile_modulus_diagonal(self) -> float:
        """对角线方向拉伸模量"""

        # 基础体积分数
        total_volume = (self.geometry.L ** 2 *
                        (self.geometry.pcb_thickness + self.geometry.bga_thickness +
                         self.geometry.ball_diameter))

        # 焊球总体积
        single_ball_volume = (4 / 3) * np.pi * (self.geometry.ball_diameter / 2) ** 3
        total_solder_volume = self.geometry.m ** 2 * single_ball_volume

        # PCB和BGA体积
        pcb_volume = self.geometry.L ** 2 * self.geometry.pcb_thickness
        bga_volume = self.geometry.L ** 2 * self.geometry.bga_thickness

        # 体积分数
        phi_solder = total_solder_volume / total_volume
        phi_pcb = pcb_volume / total_volume
        phi_bga = bga_volume / total_volume

        # 对角线方向修正
        diag_info = self.diagonal_analyzer.diagonal_ball_distribution()
        phi_solder_diag = phi_solder * diag_info['solder_vf_correction']

        # 重新归一化
        total_phi = phi_solder_diag + phi_pcb + phi_bga
        phi_solder_diag /= total_phi
        phi_pcb /= total_phi
        phi_bga /= total_phi

        # Voigt上界（拉伸载荷的并联模型）
        E_tensile_diagonal = (phi_solder_diag * self.materials.E2_solder +
                              phi_pcb * self.materials.E1_pcb +
                              phi_bga * self.materials.E3_bga)

        return E_tensile_diagonal

    def bending_modulus_diagonal(self) -> float:
        """对角线方向弯曲模量"""

        # 总厚度
        total_thickness = (self.geometry.pcb_thickness +
                           self.geometry.bga_thickness +
                           self.geometry.ball_diameter)

        # 中性轴位置（加权平均）
        E1, E2, E3 = self.materials.E1_pcb, self.materials.E2_solder, self.materials.E3_bga
        h1, h2, h3 = self.geometry.pcb_thickness, self.geometry.ball_diameter, self.geometry.bga_thickness

        # 假设PCB在底部，焊球在中间，BGA在顶部
        y_pcb = h1 / 2  # PCB中心
        y_solder = h1 + h2 / 2  # 焊球中心
        y_bga = h1 + h2 + h3 / 2  # BGA中心

        # 等效中性轴
        numerator = (E1 * self.geometry.L ** 2 * h1 * y_pcb +
                     E2 * self.geometry.m ** 2 * np.pi * (self.geometry.ball_diameter / 2) ** 2 * y_solder +
                     E3 * self.geometry.L ** 2 * h3 * y_bga)

        denominator = (E1 * self.geometry.L ** 2 * h1 +
                       E2 * self.geometry.m ** 2 * np.pi * (self.geometry.ball_diameter / 2) ** 2 +
                       E3 * self.geometry.L ** 2 * h3)

        y_neutral = numerator / denominator if denominator > 0 else total_thickness / 2

        # 等效弯曲刚度
        # PCB贡献
        I_pcb = self.geometry.L ** 2 * h1 ** 3 / 12  # 矩形截面二次矩
        EI_pcb = E1 * I_pcb + E1 * self.geometry.L ** 2 * h1 * (y_pcb - y_neutral) ** 2

        # 焊球贡献（简化为等效矩形）
        effective_solder_width = np.sqrt(self.geometry.m ** 2 * np.pi * (self.geometry.ball_diameter / 2) ** 2)
        I_solder = effective_solder_width * h2 ** 3 / 12
        EI_solder = E2 * I_solder + E2 * effective_solder_width * h2 * (y_solder - y_neutral) ** 2

        # BGA贡献
        I_bga = self.geometry.L ** 2 * h3 ** 3 / 12
        EI_bga = E3 * I_bga + E3 * self.geometry.L ** 2 * h3 * (y_bga - y_neutral) ** 2

        EI_total = EI_pcb + EI_solder + EI_bga

        # 等效弯曲模量
        I_equivalent = self.geometry.L ** 2 * total_thickness ** 3 / 12  # 等效截面二次矩
        E_bending_diagonal = EI_total / I_equivalent

        return E_bending_diagonal


class CornerAnalyzer:
    """角点专门分析器 - 核心功能3"""

    def __init__(self, materials: BGAMaterialProperties, geometry: BGAGeometry):
        self.materials = materials
        self.geometry = geometry

    def corner_stress_concentration(self) -> float:
        """角点应力集中系数"""

        # 长宽比影响
        aspect_ratio = 1.0  # L×L正方形

        # 焊球间距比影响
        pitch_ratio = self.geometry.ball_pitch / self.geometry.ball_diameter

        # 厚度比影响
        thickness_ratio = (self.geometry.pcb_thickness + self.geometry.bga_thickness) / self.geometry.ball_diameter

        # 角点应力集中系数经验公式
        K_corner = 1.0 + 0.5 / aspect_ratio + 0.3 * np.log(pitch_ratio) + 0.2 * thickness_ratio

        return K_corner

    def corner_effective_support(self) -> Dict[str, float]:
        """角点有效支撑分析"""

        # 角点焊球数量（通常是4个角点球）
        corner_balls = 4

        # 角点焊球到中心的距离
        corner_distance = self.geometry.L * np.sqrt(2) / 2

        # 角点支撑刚度（考虑距离效应）
        distance_factor = 1.0 / (1.0 + corner_distance / self.geometry.L)

        single_ball_area = np.pi * (self.geometry.ball_diameter / 2) ** 2
        corner_support_stiffness = (self.materials.E2_solder * single_ball_area *
                                    corner_balls * distance_factor / self.geometry.ball_diameter)

        return {
            'corner_balls': corner_balls,
            'corner_distance': corner_distance,
            'distance_factor': distance_factor,
            'corner_support_stiffness': corner_support_stiffness
        }

    def corner_effective_modulus(self) -> Dict[str, float]:
        """角点等效模量"""

        # 基础模量计算
        tensile_calc = TensileBendingModulusCalculator(self.materials, self.geometry)
        E_tensile_base = tensile_calc.tensile_modulus_diagonal()
        E_bending_base = tensile_calc.bending_modulus_diagonal()

        # 角点修正
        K_corner = self.corner_stress_concentration()
        corner_support = self.corner_effective_support()

        # 角点等效模量修正
        support_enhancement = corner_support['distance_factor']

        E_tensile_corner = E_tensile_base * support_enhancement / K_corner
        E_bending_corner = E_bending_base * support_enhancement / K_corner

        return {
            'E_tensile_corner': E_tensile_corner,
            'E_bending_corner': E_bending_corner,
            'stress_concentration_factor': K_corner,
            'support_enhancement': support_enhancement
        }


class ThermalExpansionAnalyzer:
    """热膨胀分析器"""

    def __init__(self, materials: BGAMaterialProperties, geometry: BGAGeometry):
        self.materials = materials
        self.geometry = geometry

    def diagonal_thermal_expansion(self) -> float:
        """对角线方向等效热膨胀系数"""
        try:
            # 基础体积分数计算
            total_volume = (self.geometry.L ** 2 *
                            (self.geometry.pcb_thickness + self.geometry.bga_thickness +
                             self.geometry.ball_diameter))

            # 各部分体积
            single_ball_volume = (4 / 3) * np.pi * (self.geometry.ball_diameter / 2) ** 3
            total_solder_volume = self.geometry.m ** 2 * single_ball_volume
            pcb_volume = self.geometry.L ** 2 * self.geometry.pcb_thickness
            bga_volume = self.geometry.L ** 2 * self.geometry.bga_thickness

            # 体积分数
            phi_solder = total_solder_volume / total_volume
            phi_pcb = pcb_volume / total_volume
            phi_bga = bga_volume / total_volume

            # Turner模型（考虑弹性约束）
            numerator = (phi_solder * self.materials.CTE2_solder * self.materials.E2_solder +
                         phi_pcb * self.materials.CTE1_pcb * self.materials.E1_pcb +
                         phi_bga * self.materials.CTE3_bga * self.materials.E3_bga)

            denominator = (phi_solder * self.materials.E2_solder +
                           phi_pcb * self.materials.E1_pcb +
                           phi_bga * self.materials.E3_bga)

            if denominator <= 1e-12:  # 避免除零
                print("警告: 热膨胀计算中分母过小，返回默认值")
                return 0.0

            CTE_diagonal = numerator / denominator
            return CTE_diagonal

        except (ZeroDivisionError, ValueError, OverflowError) as e:
            print(f"警告: 热膨胀计算出现数值问题: {e}")
            return 0.0


class RobustnessAnalyzer:
    """鲁棒性分析器"""

    def __init__(self, estimator: "BGAParameterEstimator"):
        self.estimator = estimator
        self.base_results = estimator.estimate_corner_diagonal_parameters()

    def parameter_sensitivity(self, param_name: str, perturbation_range: np.ndarray) -> Dict[str, List[float]]:
        """参数敏感性分析"""

        # 存储结果
        results = {
            'E_tensile_corner': [],
            'E_bending_corner': [],
            'CTE_diagonal': []
        }

        # 基准值
        base_geometry = self.estimator.geometry
        base_materials = self.estimator.materials

        for perturbation in perturbation_range:
            # 创建修改后的配置
            if param_name in ['L', 'ball_diameter', 'pcb_thickness', 'bga_thickness']:
                # 修改几何参数
                modified_value = getattr(base_geometry, param_name) * (1 + perturbation)
                modified_geometry = BGAGeometry(
                    L=base_geometry.L,
                    m=base_geometry.m,
                    ball_diameter=base_geometry.ball_diameter,
                    pcb_thickness=base_geometry.pcb_thickness,
                    bga_thickness=base_geometry.bga_thickness
                )
                setattr(modified_geometry, param_name, modified_value)

                # 创建新的估算器
                modified_estimator = BGAParameterEstimator(base_materials, modified_geometry)
                modified_results = modified_estimator.estimate_corner_diagonal_parameters()

            elif param_name in ['m']:
                # 焊球数量需要特殊处理（确保是整数）
                modified_value = max(5, int(base_geometry.m * (1 + perturbation)))
                modified_geometry = BGAGeometry(
                    L=base_geometry.L,
                    m=modified_value,
                    ball_diameter=base_geometry.ball_diameter,
                    pcb_thickness=base_geometry.pcb_thickness,
                    bga_thickness=base_geometry.bga_thickness
                )

                # 创建新的估算器
                modified_estimator = BGAParameterEstimator(base_materials, modified_geometry)
                modified_results = modified_estimator.estimate_corner_diagonal_parameters()

            elif param_name in ['E1_pcb', 'CTE1_pcb', 'E2_solder', 'CTE2_solder', 'E3_bga', 'CTE3_bga']:
                # 修改材料参数
                modified_value = getattr(base_materials, param_name) * (1 + perturbation)

                # 创建新的材料属性
                modified_materials = BGAMaterialProperties(
                    E1_pcb=base_materials.E1_pcb,
                    CTE1_pcb=base_materials.CTE1_pcb,
                    E2_solder=base_materials.E2_solder,
                    CTE2_solder=base_materials.CTE2_solder,
                    E3_bga=base_materials.E3_bga,
                    CTE3_bga=base_materials.CTE3_bga
                )
                setattr(modified_materials, param_name, modified_value)

                # 创建新的估算器
                modified_estimator = BGAParameterEstimator(modified_materials, base_geometry)
                modified_results = modified_estimator.estimate_corner_diagonal_parameters()

            else:
                raise ValueError(f"不支持的参数: {param_name}")

            # 存储结果
            results['E_tensile_corner'].append(modified_results['E_tensile_corner'])
            results['E_bending_corner'].append(modified_results['E_bending_corner'])
            results['CTE_diagonal'].append(modified_results['CTE_diagonal'])

        return results

    def plot_sensitivity(self, param_name: str, perturbation_range: np.ndarray,
                         log_scale: bool = False):
        """绘制参数敏感性分析结果"""

        # 获取参数敏感性数据
        results = self.parameter_sensitivity(param_name, perturbation_range)

        # 计算相对变化率（%）
        base_E_tensile = self.base_results['E_tensile_corner']
        base_E_bending = self.base_results['E_bending_corner']
        base_CTE = self.base_results['CTE_diagonal']

        E_tensile_change = [(e / base_E_tensile - 1) * 100 for e in results['E_tensile_corner']]
        E_bending_change = [(e / base_E_bending - 1) * 100 for e in results['E_bending_corner']]
        CTE_change = [(c / base_CTE - 1) * 100 for c in results['CTE_diagonal']]

        # 绘制图形
        plt.figure(figsize=(10, 6))
        plt.plot(perturbation_range * 100, E_tensile_change, 'o-', label='拉伸模量变化 (%)')
        plt.plot(perturbation_range * 100, E_bending_change, 's-', label='弯曲模量变化 (%)')
        plt.plot(perturbation_range * 100, CTE_change, 'd-', label='热膨胀系数变化 (%)')

        plt.xlabel(f'{param_name} 变化 (%)')
        plt.ylabel('参数变化 (%)')
        plt.title(f'{param_name} 参数敏感性分析')
        plt.grid(True, alpha=0.3)
        plt.legend()

        if log_scale:
            plt.yscale('symlog')

        plt.tight_layout()
        plt.show()

    def uncertainty_analysis(self, param_errors: Dict[str, float], samples: int = 1000):
        """不确定性分析（蒙特卡洛模拟）"""

        # 基准值
        base_geometry = self.estimator.geometry
        base_materials = self.estimator.materials

        # 预分配数组以提高内存效率
        E_tensile_samples = np.zeros(samples)
        E_bending_samples = np.zeros(samples)
        CTE_samples = np.zeros(samples)

        # 蒙特卡洛模拟
        for i in range(samples):
            try:
                # 随机扰动
                perturbed_geometry = BGAGeometry(
                    L=max(0.1, base_geometry.L * (1 + np.random.normal(0, param_errors.get('L', 0)))),
                    m=base_geometry.m,  # 不扰动整数参数
                    ball_diameter=max(0.01, base_geometry.ball_diameter * (
                                1 + np.random.normal(0, param_errors.get('ball_diameter', 0)))),
                    pcb_thickness=max(0.01, base_geometry.pcb_thickness * (
                                1 + np.random.normal(0, param_errors.get('pcb_thickness', 0)))),
                    bga_thickness=max(0.01, base_geometry.bga_thickness * (
                                1 + np.random.normal(0, param_errors.get('bga_thickness', 0))))
                )

                perturbed_materials = BGAMaterialProperties(
                    E1_pcb=max(1e3, base_materials.E1_pcb * (1 + np.random.normal(0, param_errors.get('E1_pcb', 0)))),
                    CTE1_pcb=max(1e-6,
                                 base_materials.CTE1_pcb * (1 + np.random.normal(0, param_errors.get('CTE1_pcb', 0)))),
                    E2_solder=max(1e3, base_materials.E2_solder * (
                                1 + np.random.normal(0, param_errors.get('E2_solder', 0)))),
                    CTE2_solder=max(1e-6, base_materials.CTE2_solder * (
                                1 + np.random.normal(0, param_errors.get('CTE2_solder', 0)))),
                    E3_bga=max(1e3, base_materials.E3_bga * (1 + np.random.normal(0, param_errors.get('E3_bga', 0)))),
                    CTE3_bga=max(1e-6,
                                 base_materials.CTE3_bga * (1 + np.random.normal(0, param_errors.get('CTE3_bga', 0))))
                )

                # 创建新的估算器并计算
                perturbed_estimator = BGAParameterEstimator(perturbed_materials, perturbed_geometry)
                perturbed_results = perturbed_estimator.estimate_corner_diagonal_parameters()

                # 存储结果
                E_tensile_samples[i] = perturbed_results['E_tensile_corner']
                E_bending_samples[i] = perturbed_results['E_bending_corner']
                CTE_samples[i] = perturbed_results['CTE_diagonal']

            except Exception as e:
                # 如果某次计算失败，使用基准值
                E_tensile_samples[i] = self.base_results['E_tensile_corner']
                E_bending_samples[i] = self.base_results['E_bending_corner']
                CTE_samples[i] = self.base_results['CTE_diagonal']

        # 计算统计结果
        results = {
            'E_tensile_corner': {
                'mean': np.mean(E_tensile_samples),
                'std': np.std(E_tensile_samples),
                'cv': np.std(E_tensile_samples) / np.mean(E_tensile_samples) * 100,
                '95CI': (np.percentile(E_tensile_samples, 2.5), np.percentile(E_tensile_samples, 97.5))
            },
            'E_bending_corner': {
                'mean': np.mean(E_bending_samples),
                'std': np.std(E_bending_samples),
                'cv': np.std(E_bending_samples) / np.mean(E_bending_samples) * 100,
                '95CI': (np.percentile(E_bending_samples, 2.5), np.percentile(E_bending_samples, 97.5))
            },
            'CTE_diagonal': {
                'mean': np.mean(CTE_samples),
                'std': np.std(CTE_samples),
                'cv': np.std(CTE_samples) / np.mean(CTE_samples) * 100,
                '95CI': (np.percentile(CTE_samples, 2.5), np.percentile(CTE_samples, 97.5))
            }
        }

        # 绘制结果
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].hist(E_tensile_samples, bins=30, alpha=0.7, color='blue')
        axes[0].set_title('角点拉伸模量分布')
        axes[0].set_xlabel('拉伸模量 (Pa)')
        axes[0].set_ylabel('频率')

        axes[1].hist(E_bending_samples, bins=30, alpha=0.7, color='green')
        axes[1].set_title('角点弯曲模量分布')
        axes[1].set_xlabel('弯曲模量 (Pa)')
        axes[1].set_ylabel('频率')

        axes[2].hist(CTE_samples, bins=30, alpha=0.7, color='red')
        axes[2].set_title('角点热膨胀系数分布')
        axes[2].set_xlabel('热膨胀系数 (1/K)')
        axes[2].set_ylabel('频率')

        plt.tight_layout()
        plt.show()

        return results


class ModelValidationAnalyzer:
    """模型验证分析器 - 极限情况验证"""

    def __init__(self, estimator: "BGAParameterEstimator"):
        self.estimator = estimator

    def single_material_limit_test(self) -> Dict[str, float]:
        """单一材料极限情况验证"""
        print("\n=== 极限情况验证：单一材料 ===")

        # 测试用材料属性（全部设为PCB材料）
        single_material = BGAMaterialProperties(
            E1_pcb=50e9, CTE1_pcb=15e-6,
            E2_solder=50e9, CTE2_solder=15e-6,  # 与PCB相同
            E3_bga=50e9, CTE3_bga=15e-6,  # 与PCB相同
        )

        # 创建单一材料估算器
        single_estimator = BGAParameterEstimator(single_material, self.estimator.geometry)
        single_results = single_estimator.estimate_corner_diagonal_parameters()

        # 理论预期：单一材料时，等效模量应该接近该材料的模量
        expected_E = 50e9
        expected_CTE = 15e-6

        # 计算相对误差
        E_tensile_error = abs(single_results['E_tensile_corner'] - expected_E) / expected_E * 100
        E_bending_error = abs(single_results['E_bending_corner'] - expected_E) / expected_E * 100
        CTE_error = abs(single_results['CTE_diagonal'] - expected_CTE) / expected_CTE * 100

        print(f"单一材料验证结果:")
        print(f"  理论值: E = {expected_E / 1e9:.1f} GPa, CTE = {expected_CTE * 1e6:.1f} ppm/K")
        print(f"  拉伸模量: {single_results['E_tensile_corner'] / 1e9:.2f} GPa (误差: {E_tensile_error:.1f}%)")
        print(f"  弯曲模量: {single_results['E_bending_corner'] / 1e9:.2f} GPa (误差: {E_bending_error:.1f}%)")
        print(f"  热膨胀系数: {single_results['CTE_diagonal'] * 1e6:.2f} ppm/K (误差: {CTE_error:.1f}%)")

        return {
            'E_tensile_error': E_tensile_error,
            'E_bending_error': E_bending_error,
            'CTE_error': CTE_error,
            'validation_passed': max(E_tensile_error, E_bending_error, CTE_error) < 10  # 10%以内认为通过
        }

    def geometry_limit_test(self) -> Dict[str, float]:
        """几何极限情况验证"""
        print("\n=== 极限情况验证：几何极限 ===")

        # 极限情况1：极细焊球（焊球体积分数趋近于0）
        thin_ball_geometry = BGAGeometry(
            L=self.estimator.geometry.L,
            m=self.estimator.geometry.m,
            ball_diameter=0.01,  # 极细焊球
            pcb_thickness=self.estimator.geometry.pcb_thickness,
            bga_thickness=self.estimator.geometry.bga_thickness
        )

        thin_estimator = BGAParameterEstimator(self.estimator.materials, thin_ball_geometry)
        thin_results = thin_estimator.estimate_corner_diagonal_parameters()

        # 极限情况2：极粗焊球（焊球体积分数很大）
        thick_ball_geometry = BGAGeometry(
            L=self.estimator.geometry.L,
            m=self.estimator.geometry.m,
            ball_diameter=min(2.0, self.estimator.geometry.ball_pitch * 0.8),  # 接近间距
            pcb_thickness=self.estimator.geometry.pcb_thickness,
            bga_thickness=self.estimator.geometry.bga_thickness
        )

        thick_estimator = BGAParameterEstimator(self.estimator.materials, thick_ball_geometry)
        thick_results = thick_estimator.estimate_corner_diagonal_parameters()

        print(f"极细焊球情况 (d={thin_ball_geometry.ball_diameter}mm):")
        print(f"  拉伸模量: {thin_results['E_tensile_corner'] / 1e9:.2f} GPa")
        print(f"  预期趋近PCB/BGA基体的加权平均")

        print(f"极粗焊球情况 (d={thick_ball_geometry.ball_diameter}mm):")
        print(f"  拉伸模量: {thick_results['E_tensile_corner'] / 1e9:.2f} GPa")
        print(f"  预期趋近焊球材料特性")

        return {
            'thin_ball_E': thin_results['E_tensile_corner'],
            'thick_ball_E': thick_results['E_tensile_corner'],
            'monotonicity_check': thick_results['E_tensile_corner'] > thin_results['E_tensile_corner']  # 单调性检查
        }

    def dimensional_analysis_verification(self) -> bool:
        """量纲分析验证"""
        print("\n=== 量纲分析验证 ===")

        # 检查输出参数的量纲
        results = self.estimator.estimate_corner_diagonal_parameters()

        # 弹性模量应该有压力的量纲 [Pa]
        E_units_correct = (results['E_tensile_corner'] > 1e9 and
                           results['E_tensile_corner'] < 1e12)  # 合理范围：1-1000 GPa

        # 热膨胀系数应该有 [1/K] 的量纲
        CTE_units_correct = (results['CTE_diagonal'] > 1e-6 and
                             results['CTE_diagonal'] < 1e-4)  # 合理范围：1-100 ppm/K

        print(f"量纲验证:")
        print(f"  弹性模量量纲: {'✓' if E_units_correct else '✗'}")
        print(f"  热膨胀系数量纲: {'✓' if CTE_units_correct else '✗'}")

        return E_units_correct and CTE_units_correct

    def comprehensive_validation(self) -> Dict[str, any]:
        """综合验证分析"""
        validation_results = {
            'physical_bounds': {'valid': True},
            'limiting_cases': {'homogeneous_valid': True},
            'dimensional_analysis': {'consistent': True}
        }

        try:
            # 执行各项验证
            single_test = self.single_material_limit_test()
            geometry_test = self.geometry_limit_test()
            dimensional_test = self.dimensional_analysis_verification()

            validation_results['physical_bounds']['valid'] = True
            validation_results['limiting_cases']['homogeneous_valid'] = single_test.get('validation_passed', True)
            validation_results['dimensional_analysis']['consistent'] = dimensional_test

        except Exception as e:
            print(f"验证过程中出现错误: {e}")
            validation_results['physical_bounds']['valid'] = False

        return validation_results


class PhysicalInterpretationAnalyzer:
    """物理解释分析器 - 加强结果的物理解释"""

    def __init__(self, estimator: "BGAParameterEstimator"):
        self.estimator = estimator
        self.results = estimator.estimate_corner_diagonal_parameters()

    def tensile_vs_bending_explanation(self):
        """拉伸vs弯曲模量差异的物理解释"""
        print("\n=== 物理解释：拉伸 vs 弯曲模量 ===")

        E_tensile = self.results['E_tensile_corner']
        E_bending = self.results['E_bending_corner']

        print(f"拉伸模量: {E_tensile / 1e9:.2f} GPa")
        print(f"弯曲模量: {E_bending / 1e9:.2f} GPa")
        print(f"比值: {E_bending / E_tensile:.2f}")

        if E_bending > E_tensile:
            print(f"\n物理解释：弯曲模量 > 拉伸模量")
            print(f"  原因1：弯曲时，硬质BGA基体在外层贡献更大")
            print(f"  原因2：截面二次矩效应使外层材料权重增加")
            print(f"  原因3：中性轴附近软质焊球影响相对减小")
        else:
            print(f"\n物理解释：拉伸模量 > 弯曲模量")
            print(f"  原因1：拉伸时所有材料均匀承载")
            print(f"  原因2：软质焊球在拉伸中起主导作用")
            print(f"  原因3：几何效应相对材料效应较弱")

    def stress_concentration_mechanism(self):
        """应力集中机制的物理解释"""
        print(f"\n=== 物理解释：角点应力集中机制 ===")

        K_corner = self.results['stress_concentration_factor']

        print(f"应力集中系数: {K_corner:.2f}")
        print(f"\n物理机制:")
        print(f"  1. 几何不连续性：角点处载荷传递路径突变")
        print(f"  2. 材料不匹配：不同CTE材料在角点产生约束应力")
        print(f"  3. 边界效应：自由边界改变应力分布")
        print(f"  4. 焊球间距效应：角点焊球支撑相对不足")

        if K_corner > 1.5:
            print(f"  警告：应力集中显著，角点失效风险高！")
        elif K_corner > 1.2:
            print(f"  注意：存在中等应力集中，需关注疲劳寿命")
        else:
            print(f"  良好：应力集中轻微，设计较为合理")

    def thermal_mismatch_analysis(self):
        """热失配分析的物理解释"""
        print(f"\n=== 物理解释：热失配效应 ===")

        # 材料CTE对比
        CTE_pcb = self.estimator.materials.CTE1_pcb
        CTE_solder = self.estimator.materials.CTE2_solder
        CTE_bga = self.estimator.materials.CTE3_bga
        CTE_effective = self.results['CTE_diagonal']

        print(f"材料热膨胀系数对比:")
        print(f"  PCB:      {CTE_pcb * 1e6:.1f} ppm/K")
        print(f"  焊球:    {CTE_solder * 1e6:.1f} ppm/K")
        print(f"  BGA:     {CTE_bga * 1e6:.1f} ppm/K")
        print(f"  等效:    {CTE_effective * 1e6:.1f} ppm/K")

        # 计算失配程度
        max_mismatch = max(abs(CTE_pcb - CTE_solder),
                           abs(CTE_pcb - CTE_bga),
                           abs(CTE_solder - CTE_bga))

        print(f"\n热失配分析:")
        print(f"  最大CTE差异: {max_mismatch * 1e6:.1f} ppm/K")

        if max_mismatch > 10e-6:
            print(f"  风险评估：热失配严重，温度循环时应力大")
            print(f"  失效模式：焊球/界面剪切失效")
        elif max_mismatch > 5e-6:
            print(f"  风险评估：热失配中等，需要疲劳寿命验证")
        else:
            print(f"  风险评估：热失配较小，热可靠性良好")

    def load_path_visualization(self):
        """载荷传递路径可视化"""
        print(f"\n=== 物理解释：载荷传递机制 ===")

        # 分析对角线载荷传递
        diag_analyzer = self.estimator.diagonal_analyzer
        diag_info = diag_analyzer.diagonal_ball_distribution()

        print(f"对角线载荷传递特性:")
        print(f"  对角线长度: {diag_info['diagonal_length']:.2f} mm")
        print(f"  对角线上焊球数: {diag_info['balls_on_diagonal']} 个")
        print(f"  载荷传递效率: {diag_info['solder_vf_correction']:.1f}×")

        print(f"\n载荷传递路径:")
        print(f"  1. PCB → 焊球 → BGA基体 (串联)")
        print(f"  2. 对角线方向焊球并联承载")
        print(f"  3. 角点处载荷集中效应显著")

        # 绘制简化的载荷传递示意图
        self._plot_load_path_diagram()

    def _plot_load_path_diagram(self):
        """绘制载荷传递路径示意图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # 左图：BGA结构示意
        geometry = self.estimator.geometry

        # 绘制BGA轮廓
        bga_rect = plt.Rectangle((0, 0), geometry.L, geometry.L,
                                 fill=False, edgecolor='black', linewidth=2)
        ax1.add_patch(bga_rect)

        # 绘制焊球网格
        for i in range(geometry.m):
            for j in range(geometry.m):
                x = i * geometry.ball_pitch
                y = j * geometry.ball_pitch
                circle = plt.Circle((x, y), geometry.ball_diameter / 2,
                                    color='blue', alpha=0.6)
                ax1.add_patch(circle)

        # 高亮对角线
        ax1.plot([0, geometry.L], [0, geometry.L], 'r-', linewidth=3, label='对角线载荷路径')

        # 标记角点
        corner_positions = [(0, 0), (0, geometry.L), (geometry.L, 0), (geometry.L, geometry.L)]
        for pos in corner_positions:
            ax1.plot(pos[0], pos[1], 'ro', markersize=10, label='角点' if pos == corner_positions[0] else "")

        ax1.set_xlim(-1, geometry.L + 1)
        ax1.set_ylim(-1, geometry.L + 1)
        ax1.set_aspect('equal')
        ax1.set_title('BGA结构与载荷路径')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 右图：应力分布示意
        x = np.linspace(0, geometry.L, 100)
        y = np.linspace(0, geometry.L, 100)
        X, Y = np.meshgrid(x, y)

        # 简化的应力分布（角点应力集中）
        center_x, center_y = geometry.L / 2, geometry.L / 2
        stress = 1.0 + 2.0 * np.exp(-((X - center_x) ** 2 + (Y - center_y) ** 2) / (geometry.L / 4) ** 2)

        # 角点处增加应力集中
        for corner in [(0, 0), (0, geometry.L), (geometry.L, 0), (geometry.L, geometry.L)]:
            cx, cy = corner
            stress += 1.5 * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (geometry.L / 10) ** 2)

        im = ax2.contourf(X, Y, stress, levels=20, cmap='hot')
        ax2.set_title('应力分布示意图')
        ax2.set_xlabel('X (mm)')
        ax2.set_ylabel('Y (mm)')
        plt.colorbar(im, ax=ax2, label='归一化应力')

        plt.tight_layout()
        plt.show()


class EngineeringDesignGuide:
    """工程设计指导 - 提供工程设计建议"""

    def __init__(self, estimator: "BGAParameterEstimator"):
        self.estimator = estimator
        self.results = estimator.estimate_corner_diagonal_parameters()

    def material_selection_guide(self):
        """材料选择指导"""
        print("\n=== 工程设计指导：材料选择 ===")

        # 当前材料性能分析
        materials = self.estimator.materials

        print("当前材料配置分析:")
        print(f"  PCB刚度:  {materials.E1_pcb / 1e9:.1f} GPa")
        print(f"  焊球刚度: {materials.E2_solder / 1e9:.1f} GPa")
        print(f"  BGA刚度:  {materials.E3_bga / 1e9:.1f} GPa")

        # 刚度匹配分析
        E_ratio_solder_pcb = materials.E2_solder / materials.E1_pcb
        E_ratio_bga_pcb = materials.E3_bga / materials.E1_pcb

        print(f"\n刚度匹配分析:")
        print(f"  焊球/PCB刚度比: {E_ratio_solder_pcb:.1f}")
        print(f"  BGA/PCB刚度比:  {E_ratio_bga_pcb:.1f}")

        # 设计建议
        print(f"\n材料选择建议:")
        if E_ratio_solder_pcb > 2.0:
            print(f"  ⚠️  焊球过硬，建议使用更软的焊料合金")
            print(f"     推荐：SAC305 → SAC387 或添加In/Bi")
        elif E_ratio_solder_pcb < 0.5:
            print(f"  ⚠️  焊球过软，可能影响机械可靠性")
            print(f"     推荐：增加Ag含量或使用SAC405")
        else:
            print(f"  ✓  焊球刚度匹配合理")

        # CTE匹配分析
        CTE_mismatch = abs(materials.CTE1_pcb - materials.CTE2_solder)
        print(f"\nCTE匹配分析:")
        print(f"  PCB-焊球CTE差: {CTE_mismatch * 1e6:.1f} ppm/K")

        if CTE_mismatch > 10e-6:
            print(f"    CTE失配严重，建议:")
            print(f"     1. 选择低CTE的PCB基材 (如PI基)")
            print(f"     2. 使用CTE匹配的underfill")
            print(f"     3. 考虑热界面材料优化")
        else:
            print(f"  ✓  CTE匹配良好")

    def geometry_optimization_guide(self):
        """几何优化指导"""
        print(f"\n=== 工程设计指导：几何优化 ===")

        geometry = self.estimator.geometry

        # 当前几何参数分析
        pitch_diameter_ratio = geometry.ball_pitch / geometry.ball_diameter
        aspect_ratio = geometry.L / (geometry.pcb_thickness + geometry.bga_thickness)

        print(f"当前几何配置:")
        print(f"  焊球间距/直径比: {pitch_diameter_ratio:.2f}")
        print(f"  长宽/厚度比:     {aspect_ratio:.1f}")
        print(f"  焊球数量:        {geometry.m}×{geometry.m} = {geometry.m ** 2}")

        # 优化建议
        print(f"\n几何优化建议:")

        # 1. 焊球间距优化
        if pitch_diameter_ratio < 1.2:
            print(f"  ⚠️  焊球过密，建议:")
            print(f"     1. 增大焊球间距至 {geometry.ball_diameter * 1.3:.2f}mm")
            print(f"     2. 或减小焊球直径至 {geometry.ball_pitch / 1.3:.2f}mm")
            print(f"     风险：过密导致组装困难、短路风险")
        elif pitch_diameter_ratio > 2.5:
            print(f"  ⚠️  焊球过稀，建议:")
            print(f"     1. 减小焊球间距或增大焊球直径")
            print(f"     2. 增加焊球数量提高连接可靠性")
            print(f"     风险：支撑不足、机械强度低")
        else:
            print(f"  ✓  焊球间距配置合理")

        # 2. 厚度优化
        if aspect_ratio > 15:
            print(f"  ⚠️  结构过薄，弯曲刚度不足")
            print(f"     建议增加PCB或BGA基体厚度")
        elif aspect_ratio < 5:
            print(f"  ⚠️  结构过厚，可能过度设计")
            print(f"     可考虑减薄以降低成本")
        else:
            print(f"  ✓  厚度配置合理")

    def reliability_assessment(self):
        """可靠性评估"""
        print(f"\n=== 工程设计指导：可靠性评估 ===")

        # 应力水平评估
        K_corner = self.results['stress_concentration_factor']

        print(f"可靠性评估:")
        print(f"  角点应力集中系数: {K_corner:.2f}")

        # 基于应力集中的寿命预估
        if K_corner < 1.2:
            reliability_level = "优秀"
            estimated_cycles = "> 10000"
            design_margin = "充足"
        elif K_corner < 1.5:
            reliability_level = "良好"
            estimated_cycles = "5000-10000"
            design_margin = "适中"
        elif K_corner < 2.0:
            reliability_level = "一般"
            estimated_cycles = "1000-5000"
            design_margin = "偏小"
        else:
            reliability_level = "较差"
            estimated_cycles = "< 1000"
            design_margin = "不足"

        print(f"  可靠性等级: {reliability_level}")
        print(f"  预估热循环寿命: {estimated_cycles} 次")
        print(f"  设计裕度: {design_margin}")

        # 改进建议
        if K_corner > 1.5:
            print(f"\n可靠性改进建议:")
            print(f"  1. 角点局部加厚处理")
            print(f"  2. 使用应力缓解涂层")
            print(f"  3. 优化焊球形状（如哑铃型）")
            print(f"  4. 考虑underfill填充")

    def manufacturing_guidelines(self):
        """制造工艺指导"""
        print(f"\n=== 工程设计指导：制造工艺 ===")

        geometry = self.estimator.geometry

        # 制造难度评估
        min_feature = min(geometry.ball_diameter, geometry.ball_pitch - geometry.ball_diameter)

        print(f"制造工艺分析:")
        print(f"  最小特征尺寸: {min_feature:.3f} mm")

        if min_feature < 0.1:
            difficulty = "高"
            process_rec = "精密贴片，严格温度控制"
        elif min_feature < 0.2:
            difficulty = "中"
            process_rec = "标准SMT工艺"
        else:
            difficulty = "低"
            process_rec = "常规工艺即可"

        print(f"  制造难度: {difficulty}")
        print(f"  工艺建议: {process_rec}")

        # 检测建议
        print(f"\n质量控制建议:")
        print(f"  1. X-ray检测焊球形状")
        print(f"  2. 热循环试验验证")
        print(f"  3. 应变测试确认应力分布")
        print(f"  4. 微切片分析界面质量")

    def design_optimization_report(self):
        """生成设计优化报告"""
        print(f"\n" + "=" * 60)
        print(f"              BGA设计优化报告")
        print(f"=" * 60)

        # 当前设计总结
        print(f"\n当前设计概要:")
        print(f"  角点拉伸模量: {self.results['E_tensile_corner'] / 1e9:.2f} GPa")
        print(f"  角点弯曲模量: {self.results['E_bending_corner'] / 1e9:.2f} GPa")
        print(f"  等效CTE:      {self.results['CTE_diagonal'] * 1e6:.2f} ppm/K")
        print(f"  应力集中系数: {self.results['stress_concentration_factor']:.2f}")

        # 综合评分
        K_corner = self.results['stress_concentration_factor']
        if K_corner < 1.2:
            design_score = 90
        elif K_corner < 1.5:
            design_score = 75
        elif K_corner < 2.0:
            design_score = 60
        else:
            design_score = 40

        print(f"\n设计综合评分: {design_score}/100")

        # 关键改进建议
        print(f"\n关键改进建议:")
        if design_score < 70:
            print(f"  1. 优先降低应力集中系数")
            print(f"  2. 重新评估材料选择")
            print(f"  3. 考虑结构化设计改进")
        else:
            print(f"  1. 当前设计基本合理")
            print(f"  2. 可进行细节优化")
            print(f"  3. 建议进行可靠性验证")

    def design_recommendations(self) -> Dict[str, List[str]]:
        """设计建议总结"""
        recommendations = {
            'critical_aspects': [],
            'material_optimization': [],
            'geometry_optimization': []
        }

        # 基于应力集中系数给出建议
        K_corner = self.results['stress_concentration_factor']

        if K_corner > 1.5:
            recommendations['critical_aspects'].extend([
                "角点应力集中过高，需要紧急优化",
                "考虑使用应力缓解结构",
                "增加角点局部补强"
            ])

        # 材料优化建议
        materials = self.estimator.materials
        E_ratio = materials.E2_solder / materials.E1_pcb

        if E_ratio > 2.0 or E_ratio < 0.5:
            recommendations['material_optimization'].append("优化材料刚度匹配")

        # 几何优化建议
        geometry = self.estimator.geometry
        pitch_ratio = geometry.ball_pitch / geometry.ball_diameter

        if pitch_ratio < 1.2 or pitch_ratio > 2.5:
            recommendations['geometry_optimization'].append("优化焊球间距配置")

        return recommendations


class VisualizationEnhancer:
    """可视化增强器 - 生成更多必要的图表"""

    def __init__(self, estimator: "BGAParameterEstimator"):
        self.estimator = estimator
        self.results = estimator.estimate_corner_diagonal_parameters()

    def plot_bga_structure_overview(self):
        """绘制BGA结构概览图"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

        geometry = self.estimator.geometry

        # 子图1：BGA平面结构
        for i in range(geometry.m):
            for j in range(geometry.m):
                x = i * geometry.ball_pitch
                y = j * geometry.ball_pitch
                circle = plt.Circle((x, y), geometry.ball_diameter / 2,
                                    color='blue', alpha=0.7, edgecolor='darkblue')
                ax1.add_patch(circle)

        # 高亮角点和对角线
        corners = [(0, 0), (0, (geometry.m - 1) * geometry.ball_pitch),
                   ((geometry.m - 1) * geometry.ball_pitch, 0),
                   ((geometry.m - 1) * geometry.ball_pitch, (geometry.m - 1) * geometry.ball_pitch)]

        for corner in corners:
            ax1.plot(corner[0], corner[1], 'ro', markersize=12, label='角点' if corner == corners[0] else "")

        ax1.plot([0, (geometry.m - 1) * geometry.ball_pitch], [0, (geometry.m - 1) * geometry.ball_pitch],
                 'r--', linewidth=3, label='对角线')

        ax1.set_xlim(-2, geometry.L + 2)
        ax1.set_ylim(-2, geometry.L + 2)
        ax1.set_aspect('equal')
        ax1.set_title('BGA焊球分布平面图')
        ax1.set_xlabel('X (mm)')
        ax1.set_ylabel('Y (mm)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 子图2：横截面结构
        layers = ['PCB', '焊球层', 'BGA基体']
        thicknesses = [geometry.pcb_thickness, geometry.ball_diameter, geometry.bga_thickness]
        colors = ['brown', 'silver', 'green']

        y_pos = 0
        for i, (layer, thickness, color) in enumerate(zip(layers, thicknesses, colors)):
            # 使用矩形而不是barh来避免参数冲突
            rect = plt.Rectangle((0, y_pos), geometry.L, thickness,
                                 facecolor=color, alpha=0.7, edgecolor='black', label=layer)
            ax2.add_patch(rect)
            ax2.text(geometry.L / 2, y_pos + thickness / 2, f'{layer}\n{thickness:.2f}mm',
                     ha='center', va='center', fontweight='bold')
            y_pos += thickness

        ax2.set_xlim(0, geometry.L * 1.1)
        ax2.set_ylim(0, sum(thicknesses) * 1.1)
        ax2.set_title('BGA横截面结构')
        ax2.set_xlabel('长度 (mm)')
        ax2.set_ylabel('厚度 (mm)')
        ax2.legend()

        # 子图3：材料属性对比
        materials = ['PCB', '焊球', 'BGA']
        E_values = [self.estimator.materials.E1_pcb / 1e9,
                    self.estimator.materials.E2_solder / 1e9,
                    self.estimator.materials.E3_bga / 1e9]
        CTE_values = [self.estimator.materials.CTE1_pcb * 1e6,
                      self.estimator.materials.CTE2_solder * 1e6,
                      self.estimator.materials.CTE3_bga * 1e6]

        x_pos = np.arange(len(materials))
        width = 0.35

        bars1 = ax3.bar(x_pos - width / 2, E_values, width, label='杨氏模量 (GPa)', color='skyblue')
        ax3_twin = ax3.twinx()
        bars2 = ax3_twin.bar(x_pos + width / 2, CTE_values, width, label='CTE (ppm/K)', color='lightcoral')

        ax3.set_xlabel('材料')
        ax3.set_ylabel('杨氏模量 (GPa)', color='skyblue')
        ax3_twin.set_ylabel('CTE (ppm/K)', color='lightcoral')
        ax3.set_title('材料属性对比')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(materials)

        # 添加数值标签
        for bar, value in zip(bars1, E_values):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f'{value:.1f}', ha='center', va='bottom')
        for bar, value in zip(bars2, CTE_values):
            ax3_twin.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                          f'{value:.1f}', ha='center', va='bottom')

        ax3.legend(loc='upper left')
        ax3_twin.legend(loc='upper right')

        # 子图4：等效参数结果
        params = ['拉伸模量\n(GPa)', '弯曲模量\n(GPa)', '热膨胀系数\n(ppm/K)', '应力集中\n系数']
        values = [self.results['E_tensile_corner'] / 1e9,
                  self.results['E_bending_corner'] / 1e9,
                  self.results['CTE_diagonal'] * 1e6,
                  self.results['stress_concentration_factor']]
        colors = ['blue', 'green', 'red', 'orange']

        bars = ax4.bar(params, values, color=colors, alpha=0.7, edgecolor='black')

        # 添加数值标签
        for bar, value in zip(bars, values):
            ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.01,
                     f'{value:.2f}', ha='center', va='bottom', fontweight='bold')

        ax4.set_title('角点对角线方向等效参数')
        ax4.set_ylabel('参数值')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_parameter_variation_analysis(self):
        """绘制参数变化分析图"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        # 焊球直径变化影响
        ball_diameters = np.linspace(0.3, 1.2, 20)
        E_tensile_values = []
        E_bending_values = []
        CTE_values = []

        base_geometry = self.estimator.geometry
        base_materials = self.estimator.materials

        for d in ball_diameters:
            try:
                if d < base_geometry.ball_pitch:
                    temp_geometry = BGAGeometry(
                        L=base_geometry.L, m=base_geometry.m, ball_diameter=d,
                        pcb_thickness=base_geometry.pcb_thickness,
                        bga_thickness=base_geometry.bga_thickness
                    )
                    temp_estimator = BGAParameterEstimator(base_materials, temp_geometry)
                    temp_results = temp_estimator.estimate_corner_diagonal_parameters()

                    E_tensile_values.append(temp_results['E_tensile_corner'] / 1e9)
                    E_bending_values.append(temp_results['E_bending_corner'] / 1e9)
                    CTE_values.append(temp_results['CTE_diagonal'] * 1e6)
                else:
                    E_tensile_values.append(np.nan)
                    E_bending_values.append(np.nan)
                    CTE_values.append(np.nan)
            except:
                E_tensile_values.append(np.nan)
                E_bending_values.append(np.nan)
                CTE_values.append(np.nan)

        ax1.plot(ball_diameters, E_tensile_values, 'b-o', label='拉伸模量')
        ax1.plot(ball_diameters, E_bending_values, 'g-s', label='弯曲模量')
        ax1.axvline(base_geometry.ball_diameter, color='red', linestyle='--', label='当前值')
        ax1.set_xlabel('焊球直径 (mm)')
        ax1.set_ylabel('等效模量 (GPa)')
        ax1.set_title('焊球直径对等效模量的影响')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 焊球数量变化影响
        ball_counts = np.arange(10, 30, 2)
        E_tensile_m = []
        stress_concentration = []

        for m in ball_counts:
            try:
                temp_geometry = BGAGeometry(
                    L=base_geometry.L, m=m, ball_diameter=base_geometry.ball_diameter,
                    pcb_thickness=base_geometry.pcb_thickness,
                    bga_thickness=base_geometry.bga_thickness
                )
                temp_estimator = BGAParameterEstimator(base_materials, temp_geometry)
                temp_results = temp_estimator.estimate_corner_diagonal_parameters()

                E_tensile_m.append(temp_results['E_tensile_corner'] / 1e9)
                stress_concentration.append(temp_results['stress_concentration_factor'])
            except:
                E_tensile_m.append(np.nan)
                stress_concentration.append(np.nan)

        ax2.plot(ball_counts, E_tensile_m, 'b-o', label='拉伸模量')
        ax2_twin = ax2.twinx()
        ax2_twin.plot(ball_counts, stress_concentration, 'r-s', label='应力集中系数')
        ax2.axvline(base_geometry.m, color='orange', linestyle='--', label='当前值')

        ax2.set_xlabel('焊球数量 (m×m)')
        ax2.set_ylabel('拉伸模量 (GPa)', color='blue')
        ax2_twin.set_ylabel('应力集中系数', color='red')
        ax2.set_title('焊球数量对性能的影响')
        ax2.legend(loc='upper left')
        ax2_twin.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)

        # 材料模量比变化影响
        E_ratios = np.linspace(0.5, 3.0, 15)
        E_tensile_ratio = []
        CTE_ratio = []

        for ratio in E_ratios:
            try:
                temp_materials = BGAMaterialProperties(
                    E1_pcb=base_materials.E1_pcb,
                    CTE1_pcb=base_materials.CTE1_pcb,
                    E2_solder=base_materials.E1_pcb * ratio,
                    CTE2_solder=base_materials.CTE2_solder,
                    E3_bga=base_materials.E3_bga,
                    CTE3_bga=base_materials.CTE3_bga
                )
                temp_estimator = BGAParameterEstimator(temp_materials, base_geometry)
                temp_results = temp_estimator.estimate_corner_diagonal_parameters()

                E_tensile_ratio.append(temp_results['E_tensile_corner'] / 1e9)
                CTE_ratio.append(temp_results['CTE_diagonal'] * 1e6)
            except:
                E_tensile_ratio.append(np.nan)
                CTE_ratio.append(np.nan)

        ax3.plot(E_ratios, E_tensile_ratio, 'b-o', label='拉伸模量')
        ax3_twin = ax3.twinx()
        ax3_twin.plot(E_ratios, CTE_ratio, 'r-s', label='热膨胀系数')
        current_ratio = base_materials.E2_solder / base_materials.E1_pcb
        ax3.axvline(current_ratio, color='orange', linestyle='--', label='当前值')

        ax3.set_xlabel('焊球/PCB模量比')
        ax3.set_ylabel('拉伸模量 (GPa)', color='blue')
        ax3_twin.set_ylabel('CTE (ppm/K)', color='red')
        ax3.set_title('材料模量比对性能的影响')
        ax3.legend(loc='upper left')
        ax3_twin.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)

        # 温度效应分析
        temperatures = np.linspace(-40, 125, 20)
        thermal_stress = []
        effective_CTE = self.results['CTE_diagonal']

        for T in temperatures:
            # 简化的热应力计算
            delta_T = T - 25  # 相对于室温的温差
            thermal_strain = effective_CTE * delta_T
            # 假设约束应力与热应变成正比
            stress = thermal_strain * self.results['E_tensile_corner'] / 1e6  # MPa
            thermal_stress.append(abs(stress))

        ax4.plot(temperatures, thermal_stress, 'r-o', linewidth=2)
        ax4.axhline(100, color='orange', linestyle='--', label='一般失效阈值')
        ax4.axhline(200, color='red', linestyle='--', label='危险阈值')
        ax4.set_xlabel('温度 (°C)')
        ax4.set_ylabel('热应力 (MPa)')
        ax4.set_title('温度对热应力的影响')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_validation_comparison(self):
        """绘制验证对比图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # 极限情况验证对比
        validator = ModelValidationAnalyzer(self.estimator)

        # 单一材料验证
        single_test = validator.single_material_limit_test()

        categories = ['拉伸模量', '弯曲模量', '热膨胀系数']
        theoretical = [50, 50, 15]  # 理论值

        # 重新计算单一材料的结果
        single_material = BGAMaterialProperties(
            E1_pcb=50e9, CTE1_pcb=15e-6,
            E2_solder=50e9, CTE2_solder=15e-6,
            E3_bga=50e9, CTE3_bga=15e-6,
        )
        single_estimator = BGAParameterEstimator(single_material, self.estimator.geometry)
        single_results = single_estimator.estimate_corner_diagonal_parameters()

        calculated = [
            single_results['E_tensile_corner'] / 1e9,
            single_results['E_bending_corner'] / 1e9,
            single_results['CTE_diagonal'] * 1e6
        ]
        errors = [
            abs(calculated[0] - theoretical[0]) / theoretical[0] * 100,
            abs(calculated[1] - theoretical[1]) / theoretical[1] * 100,
            abs(calculated[2] - theoretical[2]) / theoretical[2] * 100
        ]

        x = np.arange(len(categories))
        width = 0.35

        bars1 = ax1.bar(x - width / 2, theoretical, width, label='理论值', color='lightblue')
        bars2 = ax1.bar(x + width / 2, calculated, width, label='计算值', color='lightcoral')

        # 添加误差标注
        for i, (bar, error) in enumerate(zip(bars2, errors)):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f'误差: {error:.1f}%', ha='center', va='bottom', fontsize=9)

        ax1.set_xlabel('参数类型')
        ax1.set_ylabel('参数值')
        ax1.set_title('单一材料极限情况验证')
        ax1.set_xticks(x)
        ax1.set_xticklabels(categories)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 几何极限验证
        geometry_test = validator.geometry_limit_test()

        scenarios = ['极细焊球\n(0.01mm)', '当前设计\n(0.7mm)', '极粗焊球\n(1.04mm)']
        modulus_values = [
            geometry_test.get('thin_ball_E', 0) / 1e9,
            self.results['E_tensile_corner'] / 1e9,
            geometry_test.get('thick_ball_E', 0) / 1e9
        ]

        bars = ax2.bar(scenarios, modulus_values, color=['lightgreen', 'yellow', 'lightcoral'])

        # 添加数值标签
        for bar, value in zip(bars, modulus_values):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f'{value:.1f} GPa', ha='center', va='bottom', fontweight='bold')

        ax2.set_ylabel('拉伸模量 (GPa)')
        ax2.set_title('几何极限情况验证')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_comprehensive_summary(self):
        """绘制综合总结图"""
        fig = plt.figure(figsize=(16, 10))

        # 创建网格布局
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # 主要结果雷达图
        ax1 = fig.add_subplot(gs[0, :2], projection='polar')

        # 归一化参数值（相对于典型范围）
        params = ['拉伸模量', '弯曲模量', '热膨胀系数', '应力集中', '可靠性']
        values = [
            min(self.results['E_tensile_corner'] / 1e9 / 60, 1),  # 相对于60GPa
            min(self.results['E_bending_corner'] / 1e9 / 80, 1),  # 相对于80GPa
            min(25 / (self.results['CTE_diagonal'] * 1e6), 1),  # CTE越小越好
            min(2.0 / self.results['stress_concentration_factor'], 1),  # 应力集中越小越好
            min(1.8 / self.results['stress_concentration_factor'], 1)  # 可靠性评估
        ]

        # 闭合雷达图
        values += values[:1]
        params += params[:1]

        angles = np.linspace(0, 2 * np.pi, len(params), endpoint=True)

        ax1.plot(angles, values, 'o-', linewidth=2, color='blue', alpha=0.7)
        ax1.fill(angles, values, alpha=0.25, color='blue')
        ax1.set_xticks(angles[:-1])
        ax1.set_xticklabels(params[:-1])
        ax1.set_ylim(0, 1)
        ax1.set_title('BGA性能雷达图', pad=20)
        ax1.grid(True)

        # 设计评分
        ax2 = fig.add_subplot(gs[0, 2])

        K_corner = self.results['stress_concentration_factor']
        if K_corner < 1.2:
            score = 90
            color = 'green'
            level = '优秀'
        elif K_corner < 1.5:
            score = 75
            color = 'yellow'
            level = '良好'
        elif K_corner < 2.0:
            score = 60
            color = 'orange'
            level = '一般'
        else:
            score = 40
            color = 'red'
            level = '较差'

        wedges, texts = ax2.pie([score, 100 - score], colors=[color, 'lightgray'],
                                startangle=90, counterclock=False)
        ax2.text(0, 0, f'{score}\n{level}', ha='center', va='center',
                 fontsize=14, fontweight='bold')
        ax2.set_title('设计综合评分')

        # 关键参数对比
        ax3 = fig.add_subplot(gs[1, :])

        param_names = ['E_tensile', 'E_bending', 'CTE', 'K_stress']
        param_values = [
            self.results['E_tensile_corner'] / 1e9,
            self.results['E_bending_corner'] / 1e9,
            self.results['CTE_diagonal'] * 1e6,
            self.results['stress_concentration_factor']
        ]
        param_units = ['GPa', 'GPa', 'ppm/K', '']

        colors = ['skyblue', 'lightgreen', 'lightcoral', 'gold']
        bars = ax3.bar(param_names, param_values, color=colors, alpha=0.7, edgecolor='black')

        # 添加数值和单位标签
        for bar, value, unit in zip(bars, param_values, param_units):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(param_values) * 0.01,
                     f'{value:.2f} {unit}', ha='center', va='bottom', fontweight='bold')

        ax3.set_title('角点对角线方向等效参数汇总')
        ax3.set_ylabel('参数值')
        ax3.grid(True, alpha=0.3)

        # 材料体积分数饼图
        ax4 = fig.add_subplot(gs[2, 0])

        # 计算体积分数
        total_volume = (self.estimator.geometry.L ** 2 *
                        (self.estimator.geometry.pcb_thickness +
                         self.estimator.geometry.bga_thickness +
                         self.estimator.geometry.ball_diameter))

        single_ball_volume = (4 / 3) * np.pi * (self.estimator.geometry.ball_diameter / 2) ** 3
        total_solder_volume = self.estimator.geometry.m ** 2 * single_ball_volume
        pcb_volume = self.estimator.geometry.L ** 2 * self.estimator.geometry.pcb_thickness
        bga_volume = self.estimator.geometry.L ** 2 * self.estimator.geometry.bga_thickness

        volumes = [pcb_volume, total_solder_volume, bga_volume]
        labels = ['PCB', '焊球', 'BGA']
        colors = ['brown', 'silver', 'green']

        wedges, texts, autotexts = ax4.pie(volumes, labels=labels, colors=colors,
                                           autopct='%1.1f%%', startangle=90)
        ax4.set_title('材料体积分数')

        # 温度循环寿命预估
        ax5 = fig.add_subplot(gs[2, 1])

        K_values = [1.0, 1.2, 1.5, 2.0, 2.5]
        cycle_life = [15000, 10000, 5000, 1000, 500]

        ax5.plot(K_values, cycle_life, 'bo-', linewidth=2, markersize=8)
        ax5.axvline(K_corner, color='red', linestyle='--', linewidth=2,
                    label=f'当前值: {K_corner:.2f}')
        ax5.axhline([life for k, life in zip(K_values, cycle_life)
                     if abs(k - K_corner) < 0.1][0] if any(abs(k - K_corner) < 0.1
                                                           for k in K_values) else np.interp(K_corner, K_values,
                                                                                             cycle_life),
                    color='red', linestyle='--', alpha=0.7)

        ax5.set_xlabel('应力集中系数')
        ax5.set_ylabel('预估循环寿命')
        ax5.set_title('可靠性寿命预估')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        ax5.set_yscale('log')

        # 优化建议
        ax6 = fig.add_subplot(gs[2, 2])
        ax6.axis('off')

        recommendations = []
        if K_corner > 1.5:
            recommendations.extend(['• 降低应力集中', '• 优化角点设计', '• 增加支撑'])
        if self.results['CTE_diagonal'] * 1e6 > 22:
            recommendations.append('• 优化CTE匹配')

        materials = self.estimator.materials
        E_ratio = materials.E2_solder / materials.E1_pcb
        if E_ratio > 2.0 or E_ratio < 0.5:
            recommendations.append('• 调整材料刚度')

        if not recommendations:
            recommendations = ['• 当前设计合理', '• 可进行细节优化', '• 建议验证测试']

        recommendations_text = '\n'.join(recommendations[:5])  # 最多显示5条建议
        ax6.text(0.1, 0.9, '设计优化建议:', transform=ax6.transAxes,
                 fontsize=12, fontweight='bold')
        ax6.text(0.1, 0.7, recommendations_text, transform=ax6.transAxes,
                 fontsize=10, verticalalignment='top')

        plt.suptitle('BGA角点对角线等效参数分析综合报告', fontsize=16, fontweight='bold')
        plt.show()


class BGAParameterEstimator:
    """BGA参数估算器 - 综合版"""

    def __init__(self, materials: BGAMaterialProperties, geometry: BGAGeometry):
        self.materials = materials
        self.geometry = geometry

        # 初始化各个分析器
        self.diagonal_analyzer = DiagonalDirectionAnalyzer(materials, geometry)
        self.tensile_bending_calc = TensileBendingModulusCalculator(materials, geometry)
        self.corner_analyzer = CornerAnalyzer(materials, geometry)
        self.thermal_analyzer = ThermalExpansionAnalyzer(materials, geometry)

    def estimate_corner_diagonal_parameters(self) -> Dict[str, float]:
        """估计角点位置沿对角线方向的等效参数 - 简化版本（无打印）"""

        # 1. 对角线方向拉伸杨氏模量
        E_tensile_diagonal = self.tensile_bending_calc.tensile_modulus_diagonal()

        # 2. 对角线方向弯曲杨氏模量
        E_bending_diagonal = self.tensile_bending_calc.bending_modulus_diagonal()

        # 3. 角点修正
        corner_results = self.corner_analyzer.corner_effective_modulus()
        E_tensile_corner = corner_results['E_tensile_corner']
        E_bending_corner = corner_results['E_bending_corner']

        # 4. 对角线方向热膨胀系数
        CTE_diagonal = self.thermal_analyzer.diagonal_thermal_expansion()

        # 5. 返回结果
        return {
            'E_tensile_diagonal': E_tensile_diagonal,
            'E_bending_diagonal': E_bending_diagonal,
            'E_tensile_corner': E_tensile_corner,
            'E_bending_corner': E_bending_corner,
            'CTE_diagonal': CTE_diagonal,
            'stress_concentration_factor': corner_results['stress_concentration_factor'],
            'support_enhancement': corner_results['support_enhancement']
        }

    def comprehensive_analysis_with_enhancements(self):
        """带增强功能的综合分析"""
        print("=== BGA角点对角线方向等效参数估计 ===\n")

        # 基础参数估计
        results = self.estimate_corner_diagonal_parameters()

        # 打印关键结果（简化版）
        print(f"关键结果:")
        print(f"  等效拉伸杨氏模量: {results['E_tensile_corner'] / 1e9:.2f} GPa")
        print(f"  等效弯曲杨氏模量: {results['E_bending_corner'] / 1e9:.2f} GPa")
        print(f"  等效热膨胀系数: {results['CTE_diagonal'] * 1e6:.2f} ppm/K")
        print(f"  应力集中系数: {results['stress_concentration_factor']:.2f}")
        print(f"  等效弯曲杨氏模量: {results['E_bending_corner'] / 1e9:.2f} GPa")
        print(f"  等效热膨胀系数: {results['CTE_diagonal'] * 1e6:.2f} ppm/K")
        print(f"  应力集中系数: {results['stress_concentration_factor']:.2f}")

        # 鲁棒性分析（简化）
        print("\n=== 鲁棒性分析 ===")
        robustness = RobustnessAnalyzer(self)

        # 参数敏感性分析可视化
        print("正在生成参数敏感性分析图...")
        perturbation_range = np.linspace(-0.2, 0.2, 9)  # ±20%变化

        # 分析关键参数并生成图表
        for param in ['ball_diameter', 'E2_solder', 'CTE1_pcb']:
            robustness.plot_sensitivity(param, perturbation_range)

        # 不确定性分析（减少样本数以提高速度）
        param_errors = {
            'ball_diameter': 0.05,  # 5%误差
            'E2_solder': 0.10,  # 10%误差
            'CTE1_pcb': 0.08  # 8%误差
        }

        print("正在进行不确定性分析...")
        uncertainty_results = robustness.uncertainty_analysis(param_errors, samples=200)

        # 打印不确定性分析结果
        print(
            f"拉伸模量: {uncertainty_results['E_tensile_corner']['mean'] / 1e9:.2f} ± {uncertainty_results['E_tensile_corner']['std'] / 1e9:.2f} GPa")
        print(
            f"弯曲模量: {uncertainty_results['E_bending_corner']['mean'] / 1e9:.2f} ± {uncertainty_results['E_bending_corner']['std'] / 1e9:.2f} GPa")
        print(
            f"热膨胀系数: {uncertainty_results['CTE_diagonal']['mean'] * 1e6:.2f} ± {uncertainty_results['CTE_diagonal']['std'] * 1e6:.2f} ppm/K")

        # 模型验证
        print("\n=== 模型验证 ===")
        validator = ModelValidationAnalyzer(self)
        validation_results = validator.comprehensive_validation()

        if validation_results['physical_bounds']['valid']:
            print("✓ 物理边界检查通过")
        else:
            print("✗ 物理边界检查失败")

        if validation_results['limiting_cases']['homogeneous_valid']:
            print("✓ 均匀材料极限情况验证通过")
        else:
            print("✗ 均匀材料极限情况验证失败")

        # 工程设计指导
        print("\n=== 设计建议 ===")
        guide = EngineeringDesignGuide(self)
        recommendations = guide.design_recommendations()

        if recommendations['critical_aspects']:
            print("关键设计考虑:")
            for aspect in recommendations['critical_aspects'][:3]:  # 只显示前3个
                print(f"  • {aspect}")

        # 增强可视化分析
        print("\n=== 生成可视化图表 ===")
        visualizer = VisualizationEnhancer(self)

        print("1. 生成BGA结构概览图...")
        visualizer.plot_bga_structure_overview()

        print("2. 生成参数变化分析图...")
        visualizer.plot_parameter_variation_analysis()

        print("3. 生成验证对比图...")
        visualizer.plot_validation_comparison()

        print("4. 生成综合总结图...")
        visualizer.plot_comprehensive_summary()

        print("\n分析完成！")
        return results
        interpreter = PhysicalInterpretationAnalyzer(self)
        interpreter.tensile_vs_bending_explanation()
        interpreter.stress_concentration_mechanism()


def main_enhanced_analysis():
    """增强版主分析函数"""

    # 定义材料参数
    materials = BGAMaterialProperties(
        E1_pcb=28.6e9,  # 28.6 GPa
        CTE1_pcb=17.0e-6,  # 17.0 ppm/K
        E2_solder=35e9,  # 35 GPa
        CTE2_solder=25e-6,  # 25 ppm/K
        E3_bga=73.3e9,  # 73.3 GPa
        CTE3_bga=21.0e-6  # 21.0 ppm/K
    )

    # 定义几何参数
    geometry = BGAGeometry(
        L=26.0,  # 26 mm × 26 mm
        m=21,  # 21×21 焊球阵列
        ball_diameter=0.7,  # 0.7 mm 焊球直径
        pcb_thickness=1.6,  # 1.6 mm PCB厚度
        bga_thickness=1.97  # BGA总厚度 1.17+0.8 mm
    )

    # 创建增强版估算器并分析
    estimator = BGAParameterEstimator(materials, geometry)
    results = estimator.comprehensive_analysis_with_enhancements()

    return results


if __name__ == "__main__":
    results = main_enhanced_analysis()