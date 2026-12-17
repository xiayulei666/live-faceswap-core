# -*- coding: utf-8 -*-
r"""生成 V1.2 交付说明 .docx（给 paul 看的速览版）。

跑法：
    python scripts\make_v12_doc.py
产物：
    C:\\AI\\live-faceswap\\docs\\交付说明-V1.2.docx
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "交付说明-V1.2.docx"

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Microsoft YaHei"
style.font.size = Pt(10.5)


def h(text, level=1):
    doc.add_heading(text, level=level)


def p(text, bold=False):
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.bold = bold
    return par


def table(rows, header=True):
    t = doc.add_table(rows=1 if header else 0, cols=len(rows[0]))
    t.style = "Light Grid Accent 1"
    idx = 0
    for ri, row in enumerate(rows):
        if header and ri == 0:
            cells = t.rows[0].cells
        else:
            cells = t.add_row().cells
        for ci, val in enumerate(row):
            cells[ci].text = str(val)
    return t


h("live-faceswap V1.2 交付说明", 0)
par = doc.paragraphs[0]
par.alignment = WD_ALIGN_PARAGRAPH.CENTER
p("项目：C:\\AI\\live-faceswap　｜　版本：V1.2（2026-12-14 凌晨）　｜　状态：功能已实测，主观观感待你判断")
p("")

h("一、这一版加了什么", 1)
table([
    ["需求（paul 原话）", "做到了什么", "怎么用"],
    ["添加、删除声音样本",
     "上传参考音频（wav/mp3/m4a）→ 自动转 44.1kHz 单声道 wav → 进音色下拉；"
     "删除后文件挪进回收目录，可「撤销删除」还原",
     "页面卡④ 声音样本"],
    ["启停变声器",
     "音色下拉：选一个音色即启动（首次约 13 秒出声），选「关闭」即停并释放麦克风；"
     "另有「完全停止（释放麦克风）」按钮",
     "页面卡⑤ 变声器"],
    ["选择监听原声或变声后的声音",
     "监听源下拉（原声 = 直接开麦克风；变声后 = 采 B1 母线），"
     "开始/停止监听，声音从默认播放设备出来",
     "页面卡⑥ 试听"],
    ["选择回波虚拟麦克风",
     "下拉列出本机 7 条 Voicemeeter 虚拟线（Input / In 1~5 / AUX），"
     "选哪条，变声就送到哪条母线；聊天软件里选对应母线（默认 Voicemeeter Out B1）",
     "页面卡⑤ 虚拟麦克风"],
    ["目标：看上去尽量像真的换了个人",
     "新增「唇音对齐」：把画面整体压住 N 毫秒去追变声的延迟（运行时生效，不重启管线）",
     "页面卡⑤ 唇音对齐"],
])

h("二、唇音对齐：为什么需要、要设多少", 1)
p("变声链路实测慢 240 毫秒（麦克风 → B1 母线）。画面原速出去的话，嘴会比声音快 240 毫秒 —— "
  "观众一眼就看出「不是同一个人」。所以要把画面也压住一段时间再送出去。")
p("该压多少 = 音频延迟 − 画面自己走的延迟。画面这头实测（本机实测，脚本可复现）：")
table([
    ["画面链路", "画面端到端延迟（中位数）"],
    ["直通（不换脸）", "0.8 ms"],
    ["换脸（不增强）", "47.4 ms"],
    ["换脸 + GFPGAN 增强 + TensorRT（页面默认）", "150.7 ms"],
    ["上面那档再压 300 ms 缓冲（验证机制正确）", "282.3 ms"],
])
p("→ 开增强选 90 ms，不增强选 190 ms（页面已按这个标推荐档）。")
p("页面给的档位：0 / 60 / 90 / 120 / 150 / 190 / 240 / 360 ms。"
  "开播前对着嘴型试一下，不够就 ±30 ms 调 —— 改完立刻生效，不用重启管线。", bold=True)

h("三、实测结果（全部本机真跑）", 1)
table([
    ["项", "结果"],
    ["上传样本 → 音色下拉", "4 → 5 个音色"],
    ["删除 → 撤销删除", "文件移走 → 文件回来（逐字节一致）"],
    ["试听原声 / 变声后", "PCM 4.48 秒 / peak 0.0782；PCM 6.49 秒 / peak 0.1284；真浏览器点按钮 → 真的出声、真的停"],
    ["切虚拟麦克风", "变声日志确认已切到 Voicemeeter In 1"],
    ["延迟机制", "压 300 ms → 实测 282 ms（机制正确）"],
    ["回归测试", "test_webui 98/98 通过（1 条按前提跳过）；test_voice_control 33/33；test_video_delay 7/7；翻转自测全通过"],
    ["异地解压全量包", "selfcheck 8/8（CUDA EP 生效，单帧 16.5ms）→ 异地包自己起服务跑自己的回归 → 全通过"],
    ["交付包 CRC", "核心包 188 条目、全量包 411 条目，全部通过"],
])
p("注意口径：「镜头前没人脸时，直通画面与换脸画面本来就该一样」这条是**按前提跳过**，不等于通过。")

h("四、交付包", 1)
table([
    ["包", "路径", "大小"],
    ["核心包（不含模型）", r"release\live-faceswap-core_V1.2_2026-12-14.zip", "36.1 MB"],
    ["全量包（含全部模型，可直接跑）", r"release\live-faceswap-full_V1.2_2026-12-14.zip", "5.0 GB"],
])
p("V1.0 / V1.1 的包也还在 release 目录里，没动。包名/包内顶层目录/包内 VERSION 都带版本号。")
p("变声本体不在包里（它在 C:\\AI\\ai-avatar-live，自己的环境和模型）。"
  "没有这个目录时页面会明说「变声项目不可用」，换脸部分完全不受影响；"
  "位置可以用环境变量 LFS_VOICE_PROJECT 改。")

h("五、怎么用（三步）", 1)
p("1. 双击 C:\\AI\\live-faceswap\\start_webui.bat（浏览器会自动打开 http://127.0.0.1:13008）。")
p("2. 卡① 选脸 → 卡② 点「启动换脸」；卡③ 需要推给 OBS/微信就点「开启虚拟摄像头」。")
p("3. 卡⑤ 选音色（变声起来）→ 选虚拟麦克风 → 卡⑤「唇音对齐」选 90（开增强）或 190（不增强）；"
  "卡⑥ 可先试听原声/变声后对比。")

h("六、要你判断的（代码层判不了）", 1)
p("· 对齐后的主观观感：90 ms / 190 ms 到底哪个更像「同一个人」—— 需要你对着嘴型听/看。")
p("· 音色好不好听。")
p("· 真实摄像头 30fps + 变声同时开的整链路：已知变声会吃掉约 15% 帧率（8.8 → 7.5 FPS），"
  "但没有人在镜头前的实测。")
p("· 微信/会议软件里的实际口型 —— 还要叠加平台自己的缓冲，最终值可能要按平台微调。")

h("七、8-14 上午又修掉的两个真 bug（交付包已重打）", 1)
table([
    ["bug", "现象", "根因", "修法"],
    ["一直弹命令框",
     "每 3~5 秒闪一个黑色终端窗口",
     "WebUI 查设备/查进程时调 powershell、tasklist、ffmpeg、另一个 venv 的 python —— "
     "这些是控制台程序，漏了「无窗口」标志",
     "voice_control.py / webui.py / stop_webui.py 里所有子进程统一加 "
     "CREATE_NO_WINDOW（修完 30 秒观察：终端窗口 0 个）"],
    ["变声会自己启动",
     "没人操作，变声自己起来了（占麦克风、白吃 GPU）",
     "Chrome 里程序性改 <select> 的值也会触发 change（isTrusted=false）；"
     "页面每秒刷新 + 重建下拉框误触发 onchange",
     "前端只认用户真点的（isTrusted）；服务端再要求 user:true 才启动（双层）"],
])
p("验证：修完盯 90 秒，浏览器页面开着也没有变声自启；回归 100/100 通过（含新增 2 条断言）；"
  "交付包重新打包并异地解压复验通过。", bold=True)
p("→ 你的浏览器页面请 Ctrl+R 刷新一次（服务端护栏已生效，刷新后前端那道也生效）。")

h("八、已知限制 / 将来要重做的第一件事", 1)
p("· 唇音对齐目前是「固定毫秒数」，没做按实时音频包络自适应对齐。")
p("· 变声链路的实时延迟**已经做成可测量的了**（2026-12-14 下午）："
  "页面变声卡上直接显示「链路延迟 xx ms（峰值 xx ms）· RTF · 丢块 入/出」，"
  "数据来自变声链路自己打的探针（输入采集时刻 → 输出产出时刻）。"
  "真实工况实测（变声 + 换脸 + 增强 + TRT 同时跑）："
  "修复后三档都稳在 ~90ms、零丢块，换脸帧率 30fps 满帧。")
p("· ⚠ 上面那个 90ms 是**变声链路内部**的延迟，不是「麦克风→对方耳朵」的端到端。"
  "蓝牙耳机的麦克风缓冲、Voicemeeter 的重采样与母线缓冲、聊天软件自己的缓冲、"
  "以及你耳朵这边的蓝牙播放延迟，**本轮没有量化**。")
p("· 变声参数经过固定随机种子重测（2026-12-14）：三档一律**不开 fp16**。"
  "同条件对照（管线热着、换脸同跑、换顺序复测两轮）：fp32 丢块 0、延迟中位 75~112ms；"
  "fp16 RTF 明显更高、会丢块 29~48 次、延迟峰值冲到 386~421ms。"
  "该结论绑定**本机 RTX 5070 Ti**，换卡/换驱动要重量。")
p("· 「跟随系统拾音」是**链路启动那一刻**解析的：运行中改了 Windows 默认录音设备，"
  "页面会提示「系统默认已改成 Y，正在跑的变声还在用 X」，重启一次变声才切过来"
  "（不自动重启：断 11 秒该不该由人决定）。下次启动会自动用新的系统默认。")
p("· 参考音频**当次保持原样**（在「引擎原样读参考 + 只取前 3 秒 + 这个参考文件」"
  "这组条件下，选段/降噪/归一化实测都让输出变差）。"
  "⚠ 这不是把这条路封死：条件变了就该重试，"
  "将来要重做的第一件事是**只改 --prompt-seconds（3.0→6.0）这一个变量**。")
p("· 音频延迟 240 ms 是用 gongxiao 音色、输入文件 → B1 母线量的；换音色、换音频设备会变，"
  "改链路后要重量。")
p("· 授权红线不变：换脸模型（inswapper/ArcFace/hyperswap）仅非商用研究授权；"
  "YuNet(Apache-2.0)、BiSeNet(MIT)、GFPGAN(Apache-2.0) 可商用。当前成果仅 POC / 内测。")

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(str(OUT))
print(f"已生成：{OUT}")
