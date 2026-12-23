# Forward API 开发记录

从 2026-12-21 开始记录 `forward-api`。主仓库和生成器分别提交，按 Git 提交时间从新到旧排列。时间均为本地时间，表中保留时区。功能提交记录哈希，单独更新本文件的提交按时间和标题定位。

## 已提交

### 2026-12-22（UTC−08:00）

| 提交时间 | 仓库 | 提交 | 做了什么 |
|---|---|---|---|
| 21:03:14 | 主仓库 | 记录更新 | `Record P2-D volume selection fixes and backend validation`，归档 P2-D 的提交和验证结果。 |
| 21:02:57 | 主仓库 | `9dadcc7` | P2-D 保留网格原有材料分区，检测自动体 ID 与已配置材料的冲突。 |
| 20:45:45 | 主仓库 | 记录更新 | `Record P2-B and P2-C volume overrides and validation`，归档 P2-B、P2-C 的提交和验证结果。 |
| 20:45:31 | 主仓库 | `e4b7672` | P2-B、P2-C 局部材料优先，未指定的物理条件沿用整梁设置。 |
| 20:27:04 | 主仓库 | 记录更新 | `Record P2-A volume selection commits and validation`，归档 P2-A 的提交和验证结果。 |
| 20:27:03 | 主仓库 | `71204d7` | P2-A 生成五个体积选区方法和六项局部操作，更新生成器到 `272ae16`。 |
| 20:26:47 | 生成器 | `272ae16` | P2-A 同一份 ID 关系可以同时用于整梁和局部选区。 |
| 20:07:02 | 主仓库 | 记录更新 | `Record Forward ID configuration and hash ID commits and validation`，归档 P0、P1 的提交时间和验证结果。 |
| 20:06:13 | 主仓库 | `8b3abee` | P1 引入可选 Hash ID 和网格实例名，默认仍按顺序编号。更新生成器到 `c4a3f60`。 |
| 20:06:03 | 生成器 | `c4a3f60` | P1 增加稳定的哈希编号，处理重复实例、已占用编号和冲突。 |
| 20:06:02 | 主仓库 | `e412fd3` | P0 按选区整理 ID 关系配置，更新生成器到 `400290a`。 |
| 20:05:51 | 生成器 | `400290a` | P0 支持新版 ID 配置，分别声明方法复用和编号共享，兼容旧格式。 |

### 2026-12-21（UTC−08:00）

| 提交时间 | 仓库 | 提交 | 做了什么 |
|---|---|---|---|
| 22:58:39 | 主仓库 | `f1d17d4` | Python 和 C++ 共用从 spec 生成的几何默认值，简化求解前的重复检查。 |
| 22:31:58 | 主仓库 | `b602774` | 复用已经读出的求解配置，让 C++ 的 State 负责初始化。 |
| 22:12:27 | 主仓库 | `c2271d2` | 将 Solver 的方法直接绑定到 State，补充文件网格和数组网格的原生测试。 |
| 21:57:01 | 主仓库 | `562f88d` | 减少重复的数组转换和网格扫描，保留输入错误检查。 |
| 21:35:12 | 主仓库 | `c03f57e` | 更新生成器到 `578a640`，使用新的类型推断和错误提示。 |
| 21:35:12 | 生成器 | `578a640` | 根据字段组合推断具体类型，匹配失败时提示缺少或冲突的字段。 |
| 21:07:06 | 主仓库 | `b1f90b9` | 更新生成器到 `ff7ac52`，使用生成的字段约束。 |
| 21:07:05 | 生成器 | `ff7ac52` | 从 spec 生成成组字段的约束，后端的参数提示也使用这些规则。 |
| 20:41:33 | 主仓库 | `a8c2591` | 采用生成的公开 API 清单，去掉求解配置的重复复制。 |
| 20:41:32 | 生成器 | `8d3c55b` | 生成工厂函数和辅助方法时，一起生成有序的公开 API 清单。 |
| 20:04:36 | 主仓库 | `ef08b74` | 按实际网格输入方式检查所需的求解方法，清理不需要的 nanobind 头文件。 |
| 19:38:44 | 主仓库 | `65fe29f` | 合并 Forward 绑定源码，让求解和导出共用同一套流程。 |
| 19:16:06 | 主仓库 | `f6c08a6` | 删除未使用的 CMake 和 nanobind 辅助代码，移除回归工具中的重复复制。 |
| 17:36:08 | 主仓库 | `6f5bde5` | 修复 `common` 覆盖值丢失和数组网格全局材料作用范围错误。 |
| 17:36:08 | 生成器 | `c3fc8e2` | 导出继承配置时保留用户显式填写的默认值，避免被共享配置覆盖。 |
| 14:26:39 | 主仓库 | `57127e5` | 让子模块跟踪 `forward-api`，增加材料字段双向转换测试。 |
| 14:26:39 | 生成器 | `f3bca31` | 支持 JSON 字段名与合法 Python 参数名双向转换，例如 `lambda` 和 `lambda_`。 |

## 实现与验证

### 2026-12-22 · P2-D 体积选区的特殊情况

主仓库 `9dadcc7`，生成器 `272ae16`，PolyFEM `836c923`。先用真实 C++ 后端复现，再改 [Python 建模层](python/polyfempy/_model_builder.py) 和 [回归测试](tests/test_volume_selections.py)。编号算法、生成器和 C++ 保持原样。

#### 修复了什么

用一个 Gmsh 4.1 文件表示相邻的两个单位方格，每格两个三角形，原始材料编号分别是 41 和 42。左端固定，线弹性材料的泊松比为 0.3。把左边的 E 从 1500 改成 2000，右边保留 E = 1000。

```python
import polyfem

model = polyfem.model()
beam = model.mesh(mesh="tagged.msh")
model.materials([polyfem.linear_elasticity(id=i, E=e, nu=0.3)
                 for i, e in [(41, 1500), (42, 1000)]])
beam.surface_axis(axis="-x", position=0).dirichlet(value=[0, 0])
beam.rhs(value=[0, -1])
left = beam.volume_axis(axis="-x", position=0.5, relative=True)
left.material(polyfem.linear_elasticity(E=2000, nu=0.3))
cfg = model.config()
```

- **整梁体力盖掉已有材料分区**。原来只要调用 `beam.rhs(...)`，导出时就会在局部选区后面加一条覆盖整梁的规则。右边从 42 变成了 1，后端报告找不到材料。现在，单个可变形网格有额外的材料编号时，移除只为体力添加的整梁规则，按材料编号写入体力。左侧仍可单独设为零。显式指定的整梁材料或保留整梁编号的要求继续生效。
- **自动编号与材料表撞号**。把网格右边的编号设成左侧自动得到的 2，原来求解能完成，但完整解与手写分区的最大绝对差为 `8.84 × 10⁻⁴`。[C++ 按编号存放材料](https://github.com/polyfem/polyfem/blob/836c923cba93772bfc72daeaa42c7e0fcd6ca3e2/src/polyfem/assembler/Assembler.cpp#L202-L245)，后写的材料会覆盖前一份。现在有局部选区时，若自动绑定的材料与 `model.materials(...)` 中的编号冲突，`config()` 会报出编号。给局部选区显式指定未使用的 `id=888` 后，两种编号模式的完整解都与手写分区一致。

**适用范围**。Python 只检查配置里能看到的材料编号，不扫描网格文件。多个可变形网格共用材料表时，如果无法判断额外的编号属于哪一根梁，导出会提示明确指定选区。若所有梁都受相同的体力，可以直接用 `model.rhs(...)`。

#### 哪些继续交给 C++

[GeometryLoader.cpp](https://github.com/polyfem/polyfem/blob/836c923cba93772bfc72daeaa42c7e0fcd6ca3e2/src/polyfem/mesh/GeometryLoader.cpp#L281-L297) 按顺序检查每个单元，采用第一条命中的规则，最后才查原始网格编号。[轴向条件](https://github.com/polyfem/polyfem/blob/836c923cba93772bfc72daeaa42c7e0fcd6ca3e2/src/polyfem/utils/Selection.cpp#L251-L265) 包含恰好落在分界线上的点。

| 真实后端实验 | 观察结果 |
|---|---|
| 两个选区重叠，交换创建顺序 | 先选左边和先选右边的最大绝对位移分量分别为 0.00533951 和 0.00470033，各自与第一条规则优先的手写分区一致 |
| 单元中心恰好在 x = 2/3 的分界线上 | 第一条命中的规则生效 |
| 选取 x ≤ −10，网格范围为 [0, 2] | 没有单元被选中，结果与只设整梁材料一致 |
| 同一网格加载两次，第二根沿 y 平移 2 | 两根梁分别设置材料和体力，与独立指定各区编号的手写配置一致 |
| 网格原有 41、42 两种材料，只给左边换材料 | 右边保留 42，整梁体力和局部零体力两种情况都与手写分区一致 |

以上实验使用单线程和 `Eigen::SimplicialLDLT`。默认编号与 Hash ID 分别对照手写 JSON，18 组完整解最大绝对差均为 0。另复跑 P2-B/C 的 16 组二维、2 组三维对照，最大绝对差均为 0。

#### 与 P2-B/C 的回归对比 · 2026-12-22 20:58:41（UTC−08:00）

| 检查 | P2-B/C | P2-D |
|---|---|---|
| 主仓库 | 663 项通过 | 677 项通过，另有 54 个子测试通过，2 项非 Windows 测试跳过 |
| 生成器 | 127 项通过 | 127 项通过，9 个生成文件逐字节一致，3,847 个可检查的公开签名不变 |
| 默认编号，93 个示例 | 92 个求解完成，90 个符合参考值 | 状态全部一致，552 个指标最大绝对差为 0 |
| Hash ID，93 个示例 | 92 个求解完成，90 个符合参考值 | 状态全部一致，552 个指标最大绝对差为 0 |

沿用 P2-B/C 的 C++ 扩展、示例 `8c789d5`、回归步数、求解器和容差。示例求解与排查同时进行，最后用修复后的源码重新导出两套输入，逐字节核对全部 186 份实际求解输入。与 P2-B/C 对比时只忽略运行目录和日志路径。

提交前核对了本次源码和测试文件的校验值，并用同一 C++ 扩展复跑选区测试，50 项全部通过。

原有三项例外未变。`static_two_cubes`、`5_cubes_hex` 超出参考容差，`rigid_proxy_screw` 在 Windows 读取 HDF5 的 `weight_triplets` 时类型尺寸不匹配。本地报告保存在 `build/p2d-volume-1798001304887/results.json`。

### 2026-12-22 · P2-B 和 P2-C 局部材料覆盖与条件继承

主仓库 `e4b7672`，生成器为 `272ae16`。本次只在 Forward 的 [Python 建模层](python/polyfempy/_model_builder.py) 组合整梁和局部设置。生成器、ID 分配算法和 C++ 均未改动。

```python
import polyfem

model = polyfem.model()
beam = model.mesh(mesh="beam.obj")
beam.material(polyfem.linear_elasticity(E=1000, nu=0.3))
beam.rhs(value=[0, -1])

left = beam.volume_axis(axis="-x", position=0.5, relative=True)
left.material(polyfem.linear_elasticity(E=2000, nu=0.3))
cfg = model.config()
```

| 区域 | 默认体 ID | 材料 E | 体力 |
|---|---|---|---|
| 左半边 | 2 | 2000，采用局部设置 | `[0, -1]`，沿用整梁设置 |
| 剩余部分 | 1 | 1000，保留原材料 | `[0, -1]`，保留原体力 |

**材料覆盖**。整梁保留原来的体 ID。导出时先写局部选区，再写一条覆盖整个网格的规则，使用原来的体 ID。[C++ 选区匹配](https://github.com/polyfem/polyfem/blob/836c923cba93772bfc72daeaa42c7e0fcd6ca3e2/src/polyfem/mesh/GeometryLoader.cpp#L281-L297) 对每个单元只采用第一条命中的规则。Python 不需要读取网格或自己计算单元归属。实测只包含 `id` 的列表项无法通过严格校验，所以复用生成的 `volume_selection_axis`，用 `+x`、相对位置 0 从包围盒最小 x 开始覆盖整个网格。

**条件继承**。生成器已经知道[六个操作对应的 JSON 字段](generator-config/id_relationships.json)。导出时，在每个字段中检查局部 ID 是否有自己的记录。只补缺少的材料、体力、初始速度、初始位移、初始加速度和离散阶数。局部值优先，包括显式的零值。只给局部指定体力时，材料也能继承。已有的面和点条件保持原样。

例如，调用 `left.rhs(value=[0, 0])` 后，只有左半边的体力变成零。整梁和局部设置的先后顺序不影响优先级。全局 `model.rhs(...)` 仍不能与分区体力混用。P2-D、Copy 和 Reference 不在本次范围内。

#### 验证结果 · 2026-12-22 20:37:21（UTC−08:00）

| 检查 | P2-A | P2-B 和 P2-C |
|---|---|---|
| 主仓库 | 652 项通过 | 663 项通过 |
| 生成器 | 127 项通过 | 127 项通过 |
| 默认编号，93 个示例 | 92 个完成求解，90 个符合参考值 | 状态全部相同，552 个指标最大绝对差为 0 |
| Hash ID，93 个示例 | 92 个完成求解，90 个符合参考值 | 状态全部相同，552 个指标最大绝对差为 0 |

主仓库另有 54 个子测试通过，Windows 跳过 2 个其他平台测试。9 个重新生成的文件逐字节一致，3,847 个可检查的公开签名没有变化。

**真实 C++ 对照实验**。用手写 JSON 明确指定左右两块，作为自动覆盖和继承的参照。两种编号均通过以下验证。

- 二维网格有 4 个三角形，x 范围为 −3 到 −2，左端固定。整梁 E = 1000，左半边 E = 2000，ν = 0.3，ρ = 1。分别用文件和数组输入，测试静态线弹性、瞬态 Neo-Hookean，以及沿用整梁设置、局部显式填零这两种用法。16 组完整解与手写 JSON 的最大绝对差均为 0。把左半边 E 改回 1000，16 组解都发生了变化。
- 瞬态使用 BDF，步长 0.01，共 3 步。整梁体力为 `[0, -1]`，初始位移为 `[0, 0.001]`，速度为 `[0.1, 0]`，加速度为 `[0, 1]`，离散阶数为 2。局部覆盖组将左边四个向量设为零、阶数改为 1。P2-A 记录的线弹性瞬态退出问题未在本次处理。
- 三维梁有 96 个四面体，左端固定，体力为 `[0, 0, -1]`。两组完整解与手写分区的最大绝对差均为 0。

**经典示例**。沿用 P2-A 的 C++ 扩展（PolyFEM `836c923`）、示例 `8c789d5`、单线程、求解器、回归步数和原容差。两组各自与 P2-A 对比，93 份模型配置和后端导出逐字节一致。除输出目录和日志路径外，求解输入一致。最终源码重新生成的输入与实际求解输入逐字节一致。

原有三项例外保持不变。`static_two_cubes` 和 `5_cubes_hex` 超出参考容差，`rigid_proxy_screw` 在 Windows 上读取 HDF5 的 `weight_triplets` 时类型尺寸不匹配。详见[选区回归测试](tests/test_volume_selections.py)和本地报告 `build/p2bc-volume-1798000092797/results.json`。

### 2026-12-22 · P2-A 在网格内选择体积区域

主仓库 `71204d7`，生成器 `272ae16`，分支均为 `forward-api`。

```python
import polyfem

model = polyfem.model()
beam = model.mesh(mesh="beam.obj")
left = beam.volume_axis(axis="-x", position=0.5, relative=True)
right = beam.volume_axis(axis="+x", position=0.5, relative=True)
left.material(polyfem.linear_elasticity(E=2000, nu=0.3))
right.material(polyfem.linear_elasticity(E=1000, nu=0.3))
left.rhs(value=[0, -2])
right.rhs(value=[0, -1])
```

默认模式下，梁预留体 ID 1，左右两块分别拿到 2、3。材料和体力会使用各自区域的 ID。也可以用 `polyfem.model(id_strategy="hash")`。重复选择同一区域沿用原编号。

- **形状从 spec 生成**。[input-spec.json](https://github.com/polyfem/polyfem/blob/836c923cba93772bfc72daeaa42c7e0fcd6ca3e2/json-specs/input-spec.json#L400) 的 `volume_selection` 引用了 [selection.json](https://github.com/polyfem/polyfem/blob/836c923cba93772bfc72daeaa42c7e0fcd6ca3e2/json-specs/selection.json)。生成器读取带 ID 的选区定义，自动生成 `volume_axis`、`volume_box`、`volume_sphere`、`volume_cylinder` 和 `volume_plane`。
- **六个操作只维护一份**。[ID 配置](generator-config/id_relationships.json) 把 `api` 从 `"body"` 改为 `["body", "volume"]`。`python-from-jse/generator/id_relationships.py` 让整梁和局部区域共用 `material`、`rhs`、`velocity`、`solution`、`acceleration`、`discr_order` 的目标字段。原来的单个名称仍然可用。
- **防止设置丢失**。[建模层](python/polyfempy/_model_builder.py) 阻止整梁设置和局部选区互相覆盖。[示例生成器](tools/generate_classic_contact_examples.py) 仍按体 ID 处理 `rhs`，避免把它当成面或点的边界条件。

本阶段需要分别指定左右两块的设置。不能先给整梁指定材料，再只改左半边。未实现局部覆盖、条件继承或 P2-D，未修改 C++、Copy 或 Reference。

#### 验证结果 · 2026-12-22 20:22:53（UTC−08:00）

| 检查 | P1 | P2-A |
|---|---|---|
| 主仓库 | 626 项通过 | 652 项通过 |
| 生成器 | 126 项通过 | 127 项通过 |
| 默认编号，93 个示例 | 92 个完成求解，90 个符合参考值 | 状态全部相同，552 个指标最大绝对差为 0 |
| Hash ID，93 个示例 | 92 个完成求解，90 个符合参考值 | 状态全部相同，552 个指标最大绝对差为 0 |

主仓库另有 54 个子测试通过，Windows 跳过 2 个其他平台测试。原有 3,847 个可检查的公开签名保持不变。切回 P1 配置后重新生成，9 个文件与原版逐字节相同。新配置只改变了 `builder_api_manifest.json` 和 `handle_methods.py`。在临时 spec 中增加带 `id`、`width` 的 `strip` 后，生成器自动产生了 `volume_strip`，这里只验证了生成能力。

两组示例使用与 P1 相同的 C++ 扩展（PolyFEM `836c923`）、示例 `8c789d5`、单线程、求解器、回归步数和原容差。各组与 P1 同模式相比，93 份配置和后端导出逐字节一致。排除输出目录和日志路径后，送入求解器的输入也一致。最终源码重新导出的输入与实际求解输入逐字节一致。原有三项例外仍是 `static_two_cubes`、`5_cubes_hex` 超出参考容差，以及 `rigid_proxy_screw` 在 Windows 读取 HDF5 的 `weight_triplets` 时类型尺寸不匹配。

**局部选区专项验证**。[测试](tests/test_volume_selections.py) 使用四个三角形组成的方板，左端固定，左右分别设置材料和体力。五种选区搭配两种编号方式，共 10 组静态线弹性解，均与手写分区 JSON 一致（相对容差 `1e-12`，绝对容差 `1e-14`）。另用 Neo-Hookean 材料同时设置六个操作，左右离散阶数为 1 和 2，BDF 步长 0.01，运行 3 步。两种编号下最终 20 个解分量与手写 JSON 的最大绝对差均为 0。

**额外发现**。同一方板的线弹性瞬态实验在 Windows 上退出，代码为 `0xC0000005`。P1 原包配合手写 JSON 也能复现，去掉局部选区、只保留一个体号和全局体力仍会退出。该实验独立于 93 个示例，根因尚未确认。本次未改求解器。完整本地记录在 `build/p2a-volume-1797999028990/results.json`。

### 2026-12-22 · P1 可选的 Hash ID

主仓库 `8b3abee`，生成器 `c4a3f60`。默认编号方式保持不变。

```python
import polyfem

model = polyfem.model(id_strategy="hash")
left = model.mesh(mesh="part.obj", key="left")
right = model.mesh(mesh="part.obj", key="right",
                   transformation=polyfem.transformation(translation=[2, 0]))
```

- **默认用法不变**。`polyfem.model()` 仍然从 1 开始顺序编号。只有主动选择 `"hash"` 才启用新策略。
- **同一网格可以加载多次**。`key` 是实例名，只在建模时使用，不能在同一个模型中重复。省略它时，生成器根据初始几何信息区分实例，包括路径和变换。完全相同的匿名实例按出现顺序区分。
- **改选区时保留原编号**。第一次创建选区时，用实例身份、选区类型和初始参数生成编号。之后调整选框不会断开原有绑定。再次选择相同的当前区域时，沿用已有编号。
- **撞号时保留先分配的编号**。生成器按 P0 的分组避开已知编号。发生冲突时，用第二个哈希值决定查找空号的步长。若两个自动编号碰巧冲突，先后顺序可能影响最终结果。手动指定已被自动占用的编号会报错。需要共享时继续用 `same_volume_as` 或 `same_as`。
- **项目规则与通用算法分开**。[项目配置](generator-config/builder.json) 指定上限 2,147,483,646，生成器写入清单。`python-from-jse/generator/relationship_store.py` 负责分配、预留和冲突检查。[建模接口](python/polyfempy/_model_builder.py) 接收 `key`，不把它写进求解 JSON。

建模时不会扫描网格内部的所有标签。对于已有多材料分区的网格，继续按原始体号绑定材料。给整个物体指定材料仍可能覆盖原分区。本次未修改局部体积选区或 Copy、Reference 行为。

#### 验证结果 · 2026-12-22 20:02:17（UTC−08:00）

| 检查项 | P0 | P1 |
|---|---|---|
| 主仓库 | 616 项通过 | 626 项通过 |
| 生成器 | 124 项通过 | 126 项通过 |
| 公开接口 | 3,847 个可检查的签名 | 顺序和签名全部保持一致 |

两次主仓库测试均另有 54 项子测试通过，Windows 上跳过 2 项其他平台的测试。旧版和新版关系配置仍能生成相同的绑定。与 P0 相比，9 个生成文件中只更新了编号逻辑所在的 `relationship_store.py` 以及增加编号上限的 `builder_api_manifest.json`。

| 真实 C++ 回归 | 默认编号 | Hash ID |
|---|---|---|
| 运行示例 | 93 | 93 |
| 与 P0 的输入对照 | 93 份配置及导出逐字节相同 | 90 个示例换了 224 个编号，按对应关系还原后 93 份一致 |
| 完成求解 | 92 | 92 |
| 符合示例参考值 | 90 | 90 |
| 与 P0 对比的 552 个指标 | 最大绝对差 0 | 最大绝对差 0 |

沿用 P0 的 C++ 构建、求解器、回归时间步和容差，每例单线程。两组实际求解输入对比时排除了输出目录和日志路径。Hash 组通过测试进程给示例的 `model()` 传入 `id_strategy="hash"`，没有改示例文件。两个模式都复现了原有的三项例外。`static_two_cubes` 和 `5_cubes_hex` 超出参考容差，`rigid_proxy_screw` 因 Windows 的 HDF5 数据类型尺寸不匹配而未完成。

专项验证覆盖了以下情况。

- 两个 Python 进程使用不同的随机种子，交换左右网格创建顺序，具名实例仍得到相同编号。两块板使用不同材料，两种创建顺序下的完整解都与默认模式一致。
- 将方板选框右端从 0.05 移到 0.55，绑定编号保持不变，最大绝对位移从 0.00203667 变为 0.00011235。重新选择当前范围会复用原编号，重新创建旧范围会得到新编号。
- 预占候选编号、显式编号晚到、边界文件中的标签、编号空间用尽和操作失败后的预留释放均有测试覆盖。
- 读取带体号 41 和 42 的双材料网格，按原编号绑定材料，两种模式的完整解与上次实验一致。

### 2026-12-22 · P0 统一 ID 关系配置

主仓库 `e412fd3`，生成器 `400290a`。

- **主仓库**把 [ID 配置](generator-config/id_relationships.json) 按选区类型整理。Volume 的六个方法共用一个 ID 来源。Point 用 `same_methods_as` 复用 Surface 的方法。两者共用计数器的规则单独写在 `shared_id_counters`。Curve 只预留已有编号。
- **生成器**在 `python-from-jse/generator/id_relationships.py` 里把新写法展开成原有的关系记录。旧列表和带 `relationships` 的配置仍然可用。生成时会检查无效引用、循环引用和重复分组。
- **保持原行为**。整根梁继续用 `beam.material(...)`。Volume 独立编号，Surface 和 Point 共用计数器。未改自动编号算法、局部体积选区、Copy 或 Reference。

#### 验证结果 · 2026-12-22 18:37:38（UTC−08:00）

| 检查 | 结果 |
|---|---|
| 旧配置重新生成 | 9 个文件与改前逐字节相同。 |
| 新配置重新生成 | 8 个文件逐字节相同。仅 `builder_api_manifest.json` 中 Surface 和 Point 的计数器名称从 `boundary` 改为 `surface`。18 条关系、11 个选区辅助方法和 3,847 个公开签名保持一致。 |
| 主仓库 | 改前和改后均通过 616 项测试及 54 项子测试。Windows 上跳过 2 项只适用于其他平台的测试。 |
| 生成器 | 改前 121 项通过，改后 124 项通过。新增测试覆盖新旧格式等价、方法复用与编号分组相互独立、错误配置检查。 |
| 93 个经典示例 | 93 份模型配置和后端导出与上次一致。排除本次运行的输出目录和日志路径后，93 份求解输入也一致。92 个完成求解，552 个指标与上次的最大绝对差为 0。 |

沿用上次的 C++ 构建（PolyFEM `836c923`）、示例 `8c789d5`、回归步数、求解器和容差，每例单线程。瞬态示例只跑回归指定的时间步。源码目录另有较旧的扩展，直接加载会导致 7 项数组网格测试失败。上表两次测试均显式加载 `build/lib.win-amd64-cpython-311` 中的扩展。

对照示例自带参考值，90 个通过。`static_two_cubes` 和 `5_cubes_hex` 的偏差仍超过原容差。`rigid_proxy_screw` 在 Windows 读取 HDF5 的 `weight_triplets` 时因类型尺寸不匹配未完成求解。这三项与上次相同。
