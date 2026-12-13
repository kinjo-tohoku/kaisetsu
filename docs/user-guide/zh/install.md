# 安装

## Windows（安装程序）

1. 下载最新版的安装程序：
   **<https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe>**
   （旧版本：<https://github.com/kinjo-tohoku/kaisetsu/releases>）
2. 运行下载的文件。不需要管理员权限（会安装到你自己的用户文件夹 `%LOCALAPPDATA%\Programs\kaisetsu` 中）。安装程序本身只有日语和英语界面；如果询问安装语言，请选择 English。
3. 从“开始”菜单启动“kaisetsu”。第一次启动时，可能要等 10～20 秒窗口才会出现（数值计算例程需要编译一次；之后启动会很快）。

要把界面切换为中文，请参阅[入门](getting-started.md)的 7e 节。

### “Windows 已保护你的电脑”

kaisetsu 的安装程序尚未进行代码签名，因此第一次运行时 SmartScreen 可能会显示蓝色的警告窗口。

1. 点击“更多信息”（对话框文字中的一个小链接）。
2. 会出现“仍要运行”按钮，点击它。

浏览器（Edge / Chrome）也可能以“通常不会下载此文件”之类的提示阻止下载。此时请打开下载列表，点击该文件旁边的“…”，然后选择“保留”（Edge）或“仍然保留”（Chrome）。

这两种提示的意思都是“发布者未在 Microsoft 注册”，并不是检测到了病毒。如果不放心，可以在运行之前把文件上传到 VirusTotal（<https://www.virustotal.com/>）进行检查。

### 杀毒软件把 kaisetsu.exe 当作“木马”隔离时

基于“机器学习”引擎的检测（例如趋势科技 Trend Micro，检测名称类似 `TROJ.Win32.TRX.XXPE…`）并不表示发现了某种特定的病毒，引擎只是因为该文件是用 Python 构建的未签名可执行文件而产生怀疑。（v0.1.16 时实际发生过这种情况。从 v0.1.17 起，可执行文件带有版本信息，其启动部分也由发布者重新构建，因此不太容易再被误报。）

确认方法：每个安装程序的 SHA-256 都列在 Release 页面上（各文件的“digest”）。如果在 PowerShell 中运行 `Get-FileHash <下载的文件>` 得到的值与之相同，就说明该文件正是 GitHub 从源代码自动构建的文件，中途没有被篡改。

处理方法：从杀毒软件的隔离列表中**恢复** kaisetsu.exe，或者把安装文件夹（`%LOCALAPPDATA%\Programs\kaisetsu`）加入**排除项**（例外）后重新安装。如果问题仍然存在，请在 <https://github.com/kinjo-tohoku/kaisetsu/issues> 报告检测名称（发布者会提交误报申诉）。

### 更新

kaisetsu 每天在启动时向 GitHub 查询一次是否有新版本（也可以随时使用“帮助 → 检查更新…”）。如果有新版本，会显示更新内容；请点击“下载并安装”。安装程序下载完成后，kaisetsu 会退出并启动安装程序，只需一直点击“Next”即可（设置和项目文件都会保留）。选择“跳过此版本”后，启动时将不再提示该版本。自动检查可以通过“帮助 → 启动时检查更新”关闭。

自己下载并运行新的安装程序，效果也一样（会覆盖安装旧版本）。

检查更新时只从 GitHub 读取信息，不会从你的电脑发送任何内容。在需要代理的网络中，请设置环境变量 `HTTPS_PROXY`（例如 `http://proxy.example.com:8080`）。下载的安装程序会先与 Release 中记录的 SHA-256 进行核对，然后才启动。不一致时会删除该文件并报错；如果 GitHub 过于繁忙而无法返回校验值，则只检查文件大小，日志中会显示“哈希未验证”（ハッシュ未確認）。

### 文件的保存位置

打开/保存文件对话框的默认文件夹是“文档\kaisetsu”（不存在时会自动创建）。第一次使用时，示例数据会复制到其中的“サンプルデータ”（示例数据）子文件夹。请不要把项目保存在安装文件夹（`%LOCALAPPDATA%\Programs\kaisetsu`，特别是 `_internal`）中：更新时它会被覆盖，卸载时会被删除。

### 卸载

在 Windows 的“设置 → 应用 → 安装的应用”中卸载 kaisetsu。卸载只删除安装的文件；保存在“文档\kaisetsu”等处的项目和设置会保留（数值计算例程的缓存 `%LOCALAPPDATA%\numba\Cache` 也会保留，不需要的话请手动删除）。

### 命令行版（kaisetsu-cli）

安装程序会把命令行程序 `kaisetsu-cli.exe` 与 GUI 程序 `kaisetsu.exe` 一起安装。如果安装时勾选“Add the command-line version (kaisetsu-cli) to PATH”（把命令行版添加到 PATH），就可以在新打开的命令提示符或 PowerShell 中运行 `kaisetsu-cli --help`（卸载时也会从 PATH 中移除）。用法见用户指南的 7h 节。

### zip 版

对于无法使用安装程序的电脑（公用电脑等），还提供 `kaisetsu-windows.zip`。解压后运行 `kaisetsu.exe`。更新时，解压新的 zip 并替换整个文件夹（“检查更新…”会提示有新版本并打开下载页面）。

## macOS / Linux / 已安装 Python 的 Windows

只要有 Python 3.12 或更高版本以及 [uv](https://docs.astral.sh/uv/)，就可以不使用 PyInstaller 构建版而直接安装 kaisetsu。

```bash
# 如果没有 uv（Windows 上在 PowerShell 中运行 `winget install astral-sh.uv`）
curl -LsSf https://astral.sh/uv/install.sh | sh

uv tool install "kaisetsu[gui] @ git+https://github.com/kinjo-tohoku/kaisetsu"
kaisetsu-gui --lang zh
```

命令行为 `kaisetsu --help`（GUI 为 `kaisetsu-gui`）。用 `uv tool upgrade kaisetsu` 更新（“检查更新…”只会提示有新版本）。在 Linux 上，Qt 需要 `libxcb-cursor0`、`libegl1`、`libxkbcommon0` 等库（Ubuntu：`sudo apt install libxcb-cursor0 libegl1 libxkbcommon0`）。

## 开发版（从源代码运行）

```bash
git clone https://github.com/kinjo-tohoku/kaisetsu
cd kaisetsu
uv sync --extra gui
uv run kaisetsu-gui --lang zh
```

## 运行环境

- Windows 10/11，64 位（安装程序）。macOS 和 Linux 通过 Python 使用。
- 内存 4 GB 以上。较大的 MEM 格点（例如间距 0.05 Å）需要 8 GB 以上。
- 磁盘空间：约 500 MB。

## 故障排除

- 无法启动：先卸载再重新安装。如果仍然不行，请在命令提示符中运行 `%LOCALAPPDATA%\Programs\kaisetsu\kaisetsu.exe`，并把显示的消息贴到 Issue（<https://github.com/kinjo-tohoku/kaisetsu/issues>）中。
- 日语文字显示为方框（□）：界面中的日语部分需要日语字体。请在 Windows 的“设置 → 时间和语言 → 语言和区域”中确认是否已安装日语语言包。
