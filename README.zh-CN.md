[English](README.md) | 简体中文

# Anygrasp — LiteArm SE AnyGrasp 实机抓取管线

这是 **2026-11-28** 的便携版 AnyGrasp 代码与参数（来源：
`Downloads/anygrasp`），**不是**后来 `litearm-antigravity` 里的新管线：没有 RGB
视觉提框、SAM、GraspGen，也没有新的投放点规划。代码和参数保持 11-28 交接时的值；
为了能作为独立目录运行，只做了两处结构性补充：

- `tools/check_anygrasp.py` 顶部加了两行 `litearm_paths.add_root()`，让它可以
  在便携布局里找到 `pipeline/anygrasp_client.py`；
- 本文件和 `README.md` 为本便携仓库的主入口文档；
- 评测报告与样本日志保存在 [`docs/evaluation-2026-11-28.zh-CN.md`](docs/evaluation-2026-11-28.zh-CN.md) 与 `docs/evaluation/sample-logs/`，机械臂参数与流程图也在 `docs/`。

> **实机评测摘要（2026-11-28 快照）**：单次抓取执行成功率 **782 / 834（93.8%）**，对象级（≤ 3 次）成功率 **757 / 801（94.5%）**，单物体连续 20 次实机闭环 **20 / 20（100%）**。详细统计口径与可复现命令见 [`docs/evaluation-2026-11-28.zh-CN.md`](docs/evaluation-2026-11-28.zh-CN.md)。

---

## 1. 目录

```text
Anygrasp/
  run_pick.sh                 入口，转发到 pipeline/run_pick.sh
  requirements.txt
  pipeline/                   可运行代码 + URDF
    real_pick_anygrasp_only.py
    real_pick_anygrasp.py     旧管线，部分工具仍 import
    run_pick.sh
    anygrasp_client.py
    extrinsics.py
    arm_fk.py
    litearm_paths.py
    litegrip_compat.py        固定版本 litegrip SDK 的兼容层
    litearm_description.urdf
    test_place.py
    test_drop_to_grasp.py
    logs/                     pipeline/run_pick.sh 运行时创建
  tools/                      标定、探针、体检、夹爪测试
  config/                     标定与位姿数据（便携数据根）
    calib_extrinsics.json
    calib_pixels.json
    calib_touches.json
    mount_plane.json
    place_pose.json
    robot_home.json
    calib_aruco_9.png
    README.md
    README.zh-CN.md
  docs/                       交接文档、评测报告、样本日志、流程图、机械臂参数
```

`litearm_paths.py` 会从 `pipeline/` 或 `tools/` 向上找到 `config/`，并把
`pipeline/` 放进 `sys.path`，所以三个目录可以分开，整个文件夹可以拷到任意路径。

## 2. 硬件与软件

| 项 | 参数 | 注意 |
| --- | --- | --- |
| 机械臂 | LiteArm SE，7 轴 | `/dev/ttyACM0`，独占；先断开 LiteArm Studio |
| 夹爪 | LiteGrip | 当前 rig 在 `can1`（命令行默认 `can0`），CAN ID `0x08`；工作行程 74 mm |
| 相机 | **RealSense D435i** | 1280×720 @30；深度已对齐彩色；USB3 |
| AI 盒子 | Noema Edge | `192.168.31.64:18203`，必须已加载 **GRASPNET** |
| 上位机 | Linux x86_64 | Python **3.10**（厂商 `.so` 是 cp310） |

这份快照的标定是 **D435i**：fx 910.5、fy 909.6、cx 645.1、cy 383.7，
重投影 3.16 px。**如果换 D405，不能直接套用**，要重新做标定并重拟合纸面。

### 安装

```bash
python3.10 -m venv ~/.venvs/graspnet
~/.venvs/graspnet/bin/pip install -r requirements.txt

# 两个机器人 SDK 不在 PyPI：
~/.venvs/graspnet/bin/pip install -e /path/to/litearm-python
export LITEGRIP_SRC=/path/to/litegrip-python/src

# AnyGrasp 厂商绑定（cp310 .so）：
export FLEXIV_AIDK_LIB="/path/to/flexiv_aidk/lib_py"
```

`litearm_paths.py` 还接受 `LITEARM_SDK`、`LITEARM_ROOT`、`LITEARM_URDF`，
默认路径不匹配时用环境变量覆盖。

### 夹爪 SDK（litegrip-python）

`LITEGRIP_SRC` 固定到 litegrip-python 的 `test/device-validation-20261125`
分支（commit `e206ea6`）。检出该分支并把 `LITEGRIP_SRC` 指向其 `src/` 目录；
不要修改 SDK 本身。

该版本 SDK 把单帧 MIT 入口收成私有方法，并从 `LiteGrip` 公开接口中去掉了
`poll`、`actions` 和 `get_position`，也不再接受旧的 `progress=` / `force_n=`
关键字。因此管线和夹爪工具从 `pipeline/litegrip_compat.py` 导入 `LiteGrip`：
兼容层补回 `send_mit_frame`、`poll`、`actions`（`config`、`ramp_to`）、
`get_position`（映射到 `get_state().position_mm`），接受旧关键字，其余属性
原样转发给 SDK。

**当前 rig 的 `can1` 标定：** 夹爪现在接在 `can1`，2026-09-30 的
`~/.litegrip/can1_calibration.json` 与这台单体不匹配（`open()` 走不满，
`grasp()` 会越过闭合限位直到 SDK travel guard 中止）。上 rig 运行前，先把
这台单体正确的 `can0` 标定复制成 `~/.litegrip/can1_calibration.json` 并把
`"channel"` 改为 `"can1"`，或者在 SDK 检出目录里重新运行
`examples/calibrate.py --channel can1`。运行管线和 `tools/grip_*.py` 工具时传
`--can-channel can1`；`tools/health_check.py` 和 `pipeline/test_place.py --grip`
仍然使用 `can0`。

### 硬件接口准备（新机器必看）

- **机械臂串口**：确保当前用户在 `dialout` 组（如 `sudo usermod -aG dialout $USER`，重新登录生效），且 **LiteArm Studio 已断开连接**。
- **夹爪 CAN 口**：确认 `can0`（当前 rig 为 `can1`）已启用（`ip -br link show can0`）；如未启动，按所用 CAN 卡与 LiteGrip 文档拉起接口（例如 `sudo ip link set can0 up type can bitrate <波特率>`）。

---

## 新环境快速改参数速查表

拿到本仓库部署到**自己的桌面 / 相机 / 机械臂 / AI 盒子**时，按下面这张表逐项替换即可：

| 类别 | 要改什么 | 在哪里改 / 怎么生成 | 什么时候必须改 |
| --- | --- | --- | --- |
| 连接地址 | AI 盒子 IP、机械臂串口 | 运行时传 `--ip <IP> --port <串口>`（或改脚本默认参数） | 换电脑、换 AI 盒子 IP、换串口号 |
| 相机与外参 | 相机内参 `K` 与手眼外参 `R/p` | 运行 `tools/calibrate_9pt.py` 生成 `config/calib_extrinsics.json` | **必改**：换相机（如 D435i→D405）或相机位置/桌面变动 |
| 相机深度偏置 | `DEPTH_OFFSET_MM` | 手动修改 `pipeline/real_pick_anygrasp_only.py` | 换相机型号或深度系统误差变化 |
| 桌面/垫纸平面 | `PAPER_PLANE_A/B/C` | 用 §3.2 线性拟合命令计算后，粘贴到 `pipeline/real_pick_anygrasp_only.py` | **必改**：新环境首次标定、换桌/换纸/移动纸面 |
| 抓取区域 | `GRASP_FRAMES` | 跑 `tools/measure_grasp_frame.py`（或 `update_grasp_frame.py`）后粘贴到 `pipeline/real_pick_anygrasp_only.py` | **必改**：桌面放置范围或黑胶带框位置变化 |
| 相机支架护栏 | 支架防撞平面 | 运行 `tools/record_mount_plane.py` 生成 `config/mount_plane.json` | **必改**：相机支架位置/结构变化 |
| 初始位与投放位 | `q_rad`、`tool_pose` 等 | 手摆到位后更新 `config/robot_home.json`；运行 `tools/record_place_pose.py` 生成 `config/place_pose.json` | **必改**：视野范围、支架或投放框位置变化 |
| 夹爪/物体尺寸 | `TCP_GRASP_CENTRE`、`TOOL_LENGTH`、`FINGER_MARGIN`、`GRASP_Z_RANGE`、`MAX_OBJ_HEIGHT` | 手动修改 `pipeline/real_pick_anygrasp_only.py` | 换夹爪指尖、或需要抓取超过 8~15 cm 的高物体 |

## 3. 标定 —— 完整流程

下面全是**现场物理操作**。脚本只进零重力、读机械臂 TCP，**自己不下发运动**。
先断开 LiteArm Studio，急停/断电手段放在手边。

### 3.1 相机 → 机械臂：13 点标定

1. 把 `config/calib_aruco_9.png` 按 **100%** 打印，平铺在白纸上，完全落在
   相机画面里。打印机缩放不影响解算（3D 点来自机械臂），但标签必须全部检测到。
2. 把机械臂**移出相机视野**，不要挡住标定板。
3. 运行：

   ```bash
   ~/.venvs/graspnet/bin/python tools/calibrate_9pt.py --port /dev/ttyACM0
   ```

4. 脚本拍一帧，自动找 **9 个分散的 ChArUco 板角**（7×5 板，30 mm 方格）
   + **白纸的 4 个角**（按白纸轮廓自动识别），共 **13 个点**。
5. 进入零重力后，用手拖机械臂，让**闭合的夹爪尖**按编号依次碰每个点，
   每碰一个按一次 Enter。
6. 脚本解相机→基座变换并写出：

   | 文件 | 内容 |
   | --- | --- |
   | `config/calib_extrinsics.json` | `R_base_cam`、`p_base_cam`、`K`、13 个 `base_points`、4 个 `region_corners_px`、`reproj_px` |
   | `config/calib_pixels.json` | 参考帧里的角点像素 |
   | `config/calib_touches.json` | 13 个触点的机械臂位姿 |
   | `config/calib_runs/<时间>/` | 参考帧、角点标注、每个触点的照片和关节角 |

   看 `reproj_px`：这份快照是 3.16 px；如果明显大于 ~5 px，说明某个触点或
   角点不对，重做那一个点。

### 3.2 纸面平面 —— `PAPER_PLANE_A/B/C`

`base_points` 的最后 4 个就是**白纸四角**，用它们拟合整个管线使用的纸面：

```bash
cd ~/Anygrasp
~/.venvs/graspnet/bin/python - <<'PY'
import json, numpy as np
d = json.load(open("config/calib_extrinsics.json"))
p = np.array(d["base_points"])[-4:]          # 最后 4 个 = 白纸四角
A = np.c_[np.ones(len(p)), p[:, 0], p[:, 1]]
c, *_ = np.linalg.lstsq(A, p[:, 2], rcond=None)
print("PAPER_PLANE_A/B/C =", c)
PY
```

把三个数粘到 `pipeline/real_pick_anygrasp_only.py`：

```python
PAPER_PLANE_A = -0.020726
PAPER_PLANE_B = -0.003188
PAPER_PLANE_C = +0.019187
```

当前值是 2026-11-26 的标定（拟合残差 ±0.6 mm）。
**白纸就是工作面（垫纸）**，它控制什么、什么时候必须重做，见 §4。

### 3.3 相机支架面 —— 运动护栏

支架是一块斜板，不能用"墙"的竖直面描述。用机械臂 TCP 当真值：

```bash
~/.venvs/graspnet/bin/python tools/record_mount_plane.py
```

先拍一张无人背景，进零重力，把**闭合夹爪尖**碰支架面 **3 个尽量分散的点**，
每点按 Enter。写 `config/mount_plane.json`（法向指向机械臂一侧 + 一个点 +
原始触点），并把平面画回照片核对。护栏余量 **30 mm**；可以再碰第 4 点做校验。

> 这份快照只有**支架面**护栏。如果现场支架是折弯杆，要用新版 live 树里的
> `mount_rod.json` 折线护栏。

### 3.4 抓取区 —— `GRASP_FRAMES`

抓取区是白纸上**黑色胶带 L 型角**围成的四边形，不是纸边：

```bash
~/.venvs/graspnet/bin/python tools/measure_grasp_frame.py
```

它把当前 `GRASP_FRAMES` 投影到画面，找每个角附近的胶带连通域，取**内凹顶点**，
再投影到纸面（脚本内默认 `PLANE_Z = -0.0165`），打印新的四元组和每个角到支架面的余量。把
四元组粘回 `pipeline/real_pick_anygrasp_only.py`。
> **新环境提示**：如果你的桌面高度与本快照不同，运行前请先把 `tools/measure_grasp_frame.py` 顶部的 `PLANE_Z` 改成你自己的纸面高度（可参考 §3.2 算出的 `PAPER_PLANE_A`），或改用下方的 `update_grasp_frame.py`。

当前值：

```python
GRASP_FRAMES = (
    (
        (+0.245, +0.153),
        (-0.204, +0.167),
        (-0.180, +0.430),
        (+0.224, +0.424),
    ),
)   # 449 x 277 mm
```

没有胶带标记时，可以用 `tools/update_grasp_frame.py` 按白纸轮廓内缩 25 mm
生成。检查物体是否太靠边：

```bash
~/.venvs/graspnet/bin/python tools/edge_clearance.py --min-mm 40
```

### 3.5 初始位与投放位

- `config/robot_home.json` —— 收拢到相机视野外的初始构型。若新环境相机位置变了，可让机械臂进入零重力并手拉到完全不遮挡白纸与标记的安全位置，读取当前 7 个关节角（弧度）填入 `config/robot_home.json` 的 `q_rad`；改 `q_rad` 后要重跑 `python pipeline/arm_fk.py` 做护栏检查（管线运行时也会自动检查）。
- `config/place_pose.json` —— 投放构型。零重力下把手臂摆好，然后：

  ```bash
  ~/.venvs/graspnet/bin/python tools/record_place_pose.py
  ```

  写 `tool_pose`、`flange_pose` 和 **`q_rad`**。投放段直接 `movej` 到 `q_rad`，
  不解 IK。

### 3.6 可选：纸面静态高度图

```bash
~/.venvs/graspnet/bin/python tools/build_paper_map.py
```

有 `paper_map.npz` 时用静态纸面高度；没有就每帧现测。纸或桌子动过就重建。

### 3.7 部署检查单

```bash
~/.venvs/graspnet/bin/python tools/check_anygrasp.py --ip 192.168.31.64  # AI 盒子与 GRASPNET 服务连通性
~/.venvs/graspnet/bin/python tools/health_check.py                      # 机械臂/夹爪/相机/can0
./run_pick.sh real_pick_anygrasp_only.py                                # 干跑：只打印，不动
./run_pick.sh real_pick_anygrasp_only.py --execute --stage pre          # 低速到预抓取
```

四项都正常再跑 `--execute --loop`；第一次务必有人在旁边、急停在手边。

## 4. 垫纸（白纸工作面）—— 它是什么、控制什么

**物体下面的白纸就是工作面。** 管线不假设桌面高度固定，而是以纸面为基准：

- `white_pixels()` / `find_white_region()` 在画面里找白纸；
- `fit_paper_plane()` 拟合 `z = A + B*x + C*y`；有标定值时直接用
  `PAPER_PLANE_A/B/C`（§3.2 由机械臂量出来）；
- `height_above_plane()` 把深度图换算成"物体高出纸面多少"，
  `blobs_from_height()` 用它找物体；
- `paper_z()` 用 `PAPER_PLANE` 决定抓取点和释放点的高度，所以纸面错了，
  所有抓取在 z 上都会偏；
- `FINGER_MARGIN = 4 mm` 保证指尖不碰纸；`GRASP_Z_DROP = 5 mm` 是闭合前的
  模型 z 下压量；
- `build_paper_map.py` 可以把纸面高度冻结成 `paper_map.npz`，不必每帧现测。

**什么时候必须重做：**

- 换纸、挪纸、把纸垫高/换厚度、或在物体下面加了另一层垫纸；
- 桌子移动、相机被碰过/拆装过；
- 标定后第一次上纸。

重做顺序：13 点标定（白纸四角是其中 4 个点）→ 重拟合 `PAPER_PLANE` →
如果用了静态图，重建 `paper_map.npz`。

黑色胶带是特例：胶带的深度不可信，所以 `measure_grasp_frame.py` 把胶带角
**投影到纸面**（`z = -0.0165`），不直接采信那些像素的深度。

## 5. 运行

```bash
./run_pick.sh real_pick_anygrasp_only.py --execute --loop
./run_pick.sh real_pick_anygrasp_only.py --execute
./run_pick.sh real_pick_anygrasp_only.py --execute --stage pre
./run_pick.sh real_pick_anygrasp_only.py                  # 干跑
```

包装器用 `$PYTHON`（默认 `~/.venvs/graspnet/bin/python`），并把输出 tee 到
`pipeline/logs/pick_<时间>.log`。

常用参数：`--execute`（真正运动）、`--loop`、`--stage pre/down/grasp/place`、
`--speed-joint/-cart/-contact/-place`、`--force`、`--open-mm`、
`--finger-margin`、`--ip 192.168.31.64`、`--port /dev/ttyACM0`。

## 6. 工具

| 工具 | 作用 |
| --- | --- |
| `tools/calibrate_9pt.py` | 13 点相机/机械臂标定 |
| `tools/measure_grasp_frame.py` | 按胶带 L 角重测 `GRASP_FRAMES` |
| `tools/update_grasp_frame.py` | 无胶带时按白纸轮廓内缩 25 mm |
| `tools/record_mount_plane.py` | 3 点支架面护栏 |
| `tools/record_place_pose.py` | 记录投放构型 |
| `tools/build_paper_map.py` | 可选静态纸面高度图 |
| `tools/edge_clearance.py` | 检查物体离抓取区边缘够不够 |
| `tools/health_check.py` | 只读体检：机械臂/夹爪/相机/can0 |
| `tools/check_anygrasp.py` | 只读检查 AI 盒子是否加载 GRASPNET |
| `tools/probe_anygrasp.py` | 一帧过模型，打印候选 |
| `tools/preview_anygrasp.py` | 画出模型候选 |
| `pipeline/test_place.py` / `pipeline/test_drop_to_grasp.py` | 单段运动测试 |
| `tools/grip_*.py` | 夹爪循环、力、打滑、信号速率测试 |

## 7. 本快照的参数

| 常量 | 值 |
| --- | --- |
| 相机 K（D435i） | fx 910.529、fy 909.619、cx 645.063、cy 383.695 |
| 重投影 | 3.16 px（13 点） |
| `PAPER_PLANE_A/B/C` | −0.020726 / −0.003188 / +0.019187 |
| `DEPTH_OFFSET_MM` | 11.0 |
| `ROI_PIXEL_M` | 0.00075 |
| `CAPTURE_FRAMES` | 5 |
| `FINGER_MARGIN` | 0.004 m |
| `GRASP_Z_DROP` | 0.005 m |
| `GRASP_FRAMES` | 449 × 277 mm（四个顶点见上） |
| `TCP_GRASP_CENTRE` | 0.160835 m |
| `TOOL_LENGTH` | 0.176629 m |

## 8. 说明与适用范围

- 这是 **D435i** 快照。换 D405 必须重新标定；不要把 live 树的 D405 参数混进来。
- 不包含 GraspGen、SAM、RGB 视觉提框、投放点规划。
- 运动护栏在这份快照里是**支架面**；折线杆护栏是后来才加的。
- AI 盒子必须已加载 GRASPNET 并监听 18203。
- 相机必须在 USB3 口；USB2 跑不了 1280×720@30 的彩色+深度。
- `tools/anygrasp_pick_litegrip.py`、`tools/anygrasp_bin_litegrip.py` 和
  `tools/anygrasp_stack_litegrip.py` 依赖 `litegrip_gripper`，它不在本仓库中；
  需要把 `litearm-mujoco` 树（`litegrip_gripper.py` 所在位置）加入
  `sys.path`。
- 机械臂与末端夹爪尺寸参考 [`docs/机械臂参数.zh-CN.md`](docs/机械臂参数.zh-CN.md)，完整执行流程图见 [`docs/流程全图-2026-11-26.zh-CN.md`](docs/流程全图-2026-11-26.zh-CN.md)。

## 9. 常见故障与恢复

| 现象 | 原因 | 处理方式 |
| --- | --- | --- |
| `Could not exclusively lock port /dev/ttyACM0` | LiteArm Studio 仍占用串口 | 先断开 LiteArm Studio |
| 检测返回 0 个候选（`status_code -1`） | AI 盒子 GRASPNET 服务未就绪或异常退出 | 在 Noema Edge 重载 GRASPNET，并用 `tools/check_anygrasp.py` 校验 |
| `Frame didn't arrive within 5000` / `Device or resource busy` | USB 自动挂起或 UVC 释放延迟 | 代码会自动重开相机重试（最多 4 次）；建议确认插在 USB3 口并关闭 USB 自动挂起 |
| `POS_VIOL` 锁存（J6 常见） | 关节超出软限位 | 手动把关节推回允许范围后执行 `reset()` + `clear_faults()`（或用 `tools/recover_joint_limits.py`） |
| `CYCLE ABANDONED: KeepOutViolation` | 规划路径靠近墙面（< 20 mm）或支架面（< 30 mm） | 护栏按设计拦截；若频繁触发，检查日志中的 `at (x,y,z)` 并微调投放位或支架护栏 |
| 笛卡尔段 `IKError` | 路径点逆解无解或跳变 | 释放段会自动切换 yaw 重试；抓取段自动切换下一个候选 |
| `收到 0x4E ... 但队列为空` | 固件与上位机请求/应答配对错位 | 代码会自动 `reconnect()` 重试一次，仍异常则仅跳过该轮 |
| `LOST IN TRANSIT` | `JawWatch` 在搬运途中检测到物体滑落 | 管线立即中止本轮、安全张开夹爪并返回 Home 位 |
