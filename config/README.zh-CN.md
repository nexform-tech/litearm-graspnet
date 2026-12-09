[English](README.md) | 简体中文

# 标定与位姿文件清单

读者：接手这套抓取管线的人。这里放的是**这台机器当前在用的标定/位姿文件快照**，
以及每份文件的来历和"什么时候必须重做"。完整步骤见 [`../README.zh-CN.md`](../README.zh-CN.md) §3。

> 便携包布局下，`litearm_paths.ROOT` 会直接解析到本目录 `config/`，代码读取的就是这里的文件；
> 开发机的 live tree 布局下，原件在仓库根目录，本目录是同内容副本，换机器时把文件拷回去即可。

## 文件一览

| 文件 | 内容 | 由谁生成 | 什么时候必须重做 |
| --- | --- | --- | --- |
| `calib_extrinsics.json` | 相机 → 基座的 R/t、内参 K、13 个触点（`base_points`）、白纸四角像素、可选 `xy_correction` | `tools/calibrate_9pt.py`（13 点 PnP） | 相机被碰过/拆装/重新安装 |
| `calib_pixels.json` | 标定参考帧里的 13 个角点像素 | 同上（同一次运行） | 同上 |
| `calib_touches.json` | 13 个触点的机械臂实测位姿 | 同上（同一次运行） | 同上 |
| `calib_aruco_9.png` | 标签纸，**必须 100 % 打印**、平铺在抓取区内 | 仓库自带 | 丢了就重新打印；检测不到说明打印比例不对 |
| `robot_home.json` | 初始位关节角 `q_rad`（手臂收在相机视野外） | 手工记录 | 初始位改了；改完重跑 `pipeline/arm_fk.py` 看护栏余量 |
| `place_pose.json` | 投放构型：`tool_pose` / `flange_pose` / **`q_rad`** | `tools/record_place_pose.py`（零重力拖到位） | 投放点移动了 |
| `mount_plane.json` | 相机支架斜面：`normal`（指向机械臂一侧）、`point`、原始触点 | `tools/record_mount_plane.py`（碰三点） | 支架被挪过/换过 |

## 重做命令

```bash
cd <便携包根目录>

# ① 相机 → 基座：13 点（9 个板角 + 4 个白纸角）
~/.venvs/graspnet/bin/python tools/calibrate_9pt.py
#    完了按 README §3.2 重拟合 PAPER_PLANE_A/B/C 并粘回代码

# ② 抓取区（四个胶带直角，相机测，不碰机械臂）
~/.venvs/graspnet/bin/python tools/measure_grasp_frame.py

# ③ 相机支架斜面（碰三个点）
~/.venvs/graspnet/bin/python tools/record_mount_plane.py

# ④ 投放构型（零重力拖到位后记录）
~/.venvs/graspnet/bin/python tools/record_place_pose.py
```

相机 xy 的实测修正（`calib_extrinsics.json` 里的 `xy_correction`）用
`tools/measure_frame_offset.py` 重测；重做 13 点标定后可以把 `extrinsics.CAM_XY_MATRIX`
置 `None` 对比，确认是否还需要它。
