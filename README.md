# NextBCI MuJoCo

NextBCI 的内部仿真环境。场景分别管理启动入口和本机配置，向 NextVEP 等客户端提供相机画面、状态和动作接口。

## 仿真场景

| 场景 | 当前入口 | 接口 |
| --- | --- | --- |
| Noesis 四足赛道 | [scenes/noesis](scenes/noesis) | UDP/JSON 模拟网关、第一视角 JPEG/MJPEG |
| Go2 与机械臂 | [现有 NextVEP 仿真源码](https://github.com/7h4Worker/nextvep/tree/371372bf824fea457056915d501439b9fe2fcb88/tools/mujoco) | 后续按场景接入 |

后续可按同样的场景结构增加其他机器人，也可将相机和动作接口用于 VLA 联调。

## 启动 Noesis

使用已有的 Windows MuJoCo Python 环境，准备解压后的 Noesis 赛题包和 NextVEP 模型包。按 [配置模板](scenes/noesis/noesis.example.json) 创建同目录的 `noesis.local.json`，填入解释器、赛题包和模型文件的本机路径。

从仓库根目录启动：

```powershell
.\scenes\noesis\Manage-Noesis.ps1 start
```

同一入口接受 `reload` 和 `stop`。默认 UDP 网关为 `9000`，第一视角为 `http://127.0.0.1:8770/camera/mjpeg`。以本机配置中的端口为准。

支持 `noesis-tools-root.txt` 的 Noesis Player，可在程序旁通过该文件填写本仓库 `scenes/noesis` 的绝对路径。也可用 `NEXTVEP_MUJOCO_SCRIPT` 指向本仓库的 `Manage-Noesis.ps1`。更新源码后，从同一入口重载仿真。

本机 Python 环境、赛题包、模型包、运行日志和 `noesis.local.json` 随部署管理。Noesis 源码从 [NextVEP 比赛分支提交 371372b](https://github.com/7h4Worker/nextvep/commit/371372bf824fea457056915d501439b9fe2fcb88) 提取。
