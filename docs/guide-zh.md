# ForAlign 中文使用指南

这个工程将无人机激光扫描点云（DLS）变换到地面激光扫描点云（TLS）的坐标系。粗配准利用树木位置的空间关系，精配准利用局部重叠区域的表面信息。默认只运行粗配准，便于先检查匹配。

## 先试一下自带样例

建议创建独立的 Python 3.11 或 3.12 环境。解压后进入含有 `pyproject.toml` 的目录。已激活环境时，执行以下命令即可运行基础版。

```bash
python -m pip install -e .
python -m foralign demo --out runs/demo
```

如果使用 Windows PowerShell 且暂时没有 Python 虚拟环境，可以直接使用以下命令，无需改变终端执行策略。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[full,notebook]"
.\.venv\Scripts\python.exe -m foralign demo --refine --ply --out runs/demo-full
```

在 macOS 或 Linux 中，可以使用下面的命令新建完整版环境。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[full,notebook]"
python -m foralign demo --refine --ply --out runs/demo-full
```

用浏览器打开结果目录中的 **preview.html**。青绿色表示 TLS，橙色表示 DLS。宽屏的 **Compare** 视图可同步旋转、对比初始状态和最终结果。鼠标拖动旋转，Shift 加拖动平移，滚轮缩放。**Top** 适合检查树位，**Front** 适合检查高度。预览每个平台最多抽取 30,000 个点，输出点云保持原分辨率。

## 换成自己的样地

1. 每个平台各准备地面点和非地面点两份文件，合计四份。坐标单位用米，Z 向上。两期数据应有足够的重叠，并已大致调平。
2. 复制 [examples/plot.toml](../examples/plot.toml) 并修改四个路径。相对路径以 TOML 文件所在目录为准。在 Windows 中可用正斜杠，例如 `"F:/forest/tls_ground.pcd"`。
3. 先看各平台的树干在哪个高度段最清楚。模板沿用旧版 TLS 4.5–5.0 m 和 DLS 7.5–8.5 m 的设置，均为相对地面高度。不同林分应单独判断。
4. 在已经安装完整版的环境中执行以下命令。为避免误覆盖，每次运行要选择新的输出目录。

```bash
python -m foralign register examples/plot.toml --out runs/plot1-coarse
python -m foralign register examples/plot.toml --refine --ply --out runs/plot1-full
```

点云格式支持 N×3 的 NPY、无表头的 XYZ/TXT、三列 CSV。PCD 和 PLY 需要 Open3D。程序仅读取和输出 XYZ。保留原始文件及其强度、颜色、法线等附加属性。若原始数据含有大数值投影坐标，优先用双精度保存，避免在加载之前损失精度。

## 看哪些文件

| 文件 | 用途 |
| --- | --- |
| `summary.json` | 记录实际配置、切片点数、候选树数量、匹配数量、残差和收敛情况 |
| `matches.csv` | 查看对应树基坐标、分数和最终残差。索引从 0 开始，对应各平台选中的候选树 |
| `coarse.txt` | 粗配准矩阵 |
| `transform.txt` | 从原始 DLS 到 TLS 的最终 4×4 矩阵，已包含初始变换 |
| `aligned.npy` | 变换后的 DLS 非地面点。单独精配准时对应传入的全部 DLS 点 |
| `aligned.ply` | 加上 `--ply` 后生成，可直接导入 CloudCompare |
| `preview.html` | 离线交互预览，内嵌抽样坐标。涉密样地可通过 `--no-preview` 关闭 |

只有两份已经粗配准好的点云时，直接用 `foralign refine --dls moving.pcd --tls fixed.pcd --out runs/refined`。若输入仍是原始 DLS，可追加 `--initial runs/plot1-coarse/transform.txt`。已应用过粗配准的点云不要再传同一矩阵。

## 常见问题

- **候选树太少。** 检查地面点范围、坐标单位和高度切片。对稀疏点云可调小 `min_samples`，尝试增大 `keep_fraction`。检查每簇是否仍对应一棵树。
- **没有匹配的三角形。** 先检查两片林分重叠和树位分布，再适当调大 `neighbors`。重复种植格局可能出现错误但残差很小的解，建议保留独立控制点。
- **精配准占内存。** 三维 Delaunay 建网可能消耗大量内存。先裁剪出一块重叠区域，设置 `downsample`，然后根据下采样点距选择 `alpha`。
- **精配准后变差。** 查看网格是否在树冠等稀疏区域留下空缺。可限制 `max_correspondence`，避免把点吸向过远的三角面。上限太小会导致有效对应点不足。
- **退出码 2。** 先看终端消息。若提示达到迭代上限，结果已保存但尚未满足收敛条件。命令行参数格式错误也会返回 2。

## 与旧版的关系

原版两个 notebook 逐字节保存在 [legacy](../legacy/) 下。新工程保留了原有两阶段思路，并修复了部分未定义变量、数据结构不一致和迭代矩阵未累计等问题。树干评分函数 `calculate_weighted_score` 已根据[早期提交 ed07164](https://github.com/yiliutan/ForAlign/blob/ed071640afb3b7d80a57b9d687e5cc395adcda1d/ForestAlign_corase.ipynb) 的原始实现恢复。

TLS 和 DLS 各自计算三个指标的最大值。每个指标先除以本平台对应的最大值，再将线性度、相对点数和垂直度分别乘以 0.4、0.1、0.5 后求和。某列全为零时，该列贡献为零。

配置文件沿用数组列顺序，即相对点数、线性度、垂直度。旧配置的 `weights = [1, 1, 1]` 应改为 `weights = [0.1, 0.4, 0.5]`，也可以删除这行以使用默认值。字典接口保留历史函数的参数顺序，见[调用示例](migration.md#stem-scoring)。

自带示例用于检查流程，不代表实测样地的精度。具体差异和三个误差指标的定义见 [迁移说明](migration.md)。
