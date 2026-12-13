# Installation

## Windows (installer)

1. Download the latest installer:
   **<https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe>**
   (older versions: <https://github.com/kinjo-tohoku/kaisetsu/releases>)
2. Run the downloaded file. No administrator rights are needed (it installs into your own user folder,
   `%LOCALAPPDATA%\Programs\kaisetsu`).
3. Start "kaisetsu" from the Start menu. The first start can take 10–20 seconds before the window
   appears (the numerical routines are compiled once; later starts are fast).

To switch the user interface to English, see section 7e of [Getting started](getting-started.md).

### "Windows protected your PC"

The kaisetsu installer is not code-signed yet, so SmartScreen may show a blue warning the first time.

1. Click "More info" (a small link in the text of the dialog).
2. A "Run anyway" button appears; click it.

Your browser (Edge / Chrome) may also block the download with "This file isn't commonly downloaded".
In that case open the download list, click "…" next to the file and choose "Keep" (Edge) or
"Keep anyway" (Chrome).

Both messages mean "the publisher is not registered with Microsoft"; they are not virus detections.
If you are worried, upload the file to VirusTotal (<https://www.virustotal.com/>) before running it.

### Antivirus software quarantined kaisetsu.exe as a "Trojan"

Detections by "machine learning" engines (for example Trend Micro, with names like
`TROJ.Win32.TRX.XXPE…`) do not mean that a specific virus was found; the engine is suspicious only
because the file is an unsigned executable built with Python. (This actually happened with v0.1.16.
Since v0.1.17 the executables carry version information and their start-up part is rebuilt by the
publisher, which makes such false alarms less likely.)

How to check the file: the SHA-256 of each installer is listed on the Release page (the "digest" of each
file). If `Get-FileHash <downloaded file>` in PowerShell gives the same value, the file is exactly the one
GitHub built automatically from the source code and has not been altered on the way.

What to do: **restore** kaisetsu.exe from the quarantine list of your antivirus software, or add the
install folder (`%LOCALAPPDATA%\Programs\kaisetsu`) to its **exceptions** and reinstall.
If it keeps happening, please report the detection name at <https://github.com/kinjo-tohoku/kaisetsu/issues>
(the publisher will file a false-positive report).

### Updates

Once a day at start-up kaisetsu asks GitHub whether a newer version exists (you can also use
Help → "Check for updates…" at any time). If there is one, the changes are shown; click
"Download and install". After the installer has been downloaded, kaisetsu closes and the installer starts;
just click "Next" (your settings and project files are kept). "Skip this version" stops the start-up
notice for that version. The automatic check can be switched off with Help → "Check for updates at startup".

Downloading and running a new installer yourself does the same (it installs over the old version).

The check only reads from GitHub; nothing is sent from your computer. On networks that need a proxy,
set the environment variable `HTTPS_PROXY` (for example `http://proxy.example.com:8080`).
The downloaded installer is verified against the SHA-256 recorded in the Release before it is started
(if it does not match, it is deleted and an error is shown; if GitHub is too busy to return the checksum,
only the size is checked and the log says "hash not verified").

### Where files are saved

The default folder of the open/save dialogs is "Documents\kaisetsu" (created if missing).
The sample data are copied into its "サンプルデータ" (sample data) sub-folder the first time.
Do not save projects inside the install folder (`%LOCALAPPDATA%\Programs\kaisetsu`, especially
`_internal`): it is overwritten by updates and removed by uninstalling.

### Uninstall

Remove kaisetsu from Windows "Settings → Apps → Installed apps".
Only the installed files are removed; projects and settings saved in "Documents\kaisetsu" and elsewhere
remain (the cache of the numerical routines, `%LOCALAPPDATA%\numba\Cache`, also remains; delete it by
hand if you do not need it).

### Command-line version (kaisetsu-cli)

The installer installs the command-line program `kaisetsu-cli.exe` together with the GUI `kaisetsu.exe`.
If you tick "Add the command-line version (kaisetsu-cli) to PATH" during installation, you can run
`kaisetsu-cli --help` in a newly opened Command Prompt or PowerShell (uninstalling also removes it from
PATH). See section 7h of the user guide for how to use it.

### Zip version

For computers where the installer cannot be used (shared PCs and the like) there is also
`kaisetsu-windows.zip`. Extract it and run `kaisetsu.exe`. To update, extract the new zip and replace the
whole folder ("Check for updates…" tells you about a new version and opens the download page).

## macOS / Linux / Windows with Python

With Python 3.12 or newer and [uv](https://docs.astral.sh/uv/) you can install kaisetsu without the
PyInstaller build.

```bash
# if uv is missing (on Windows, in PowerShell: `winget install astral-sh.uv`)
curl -LsSf https://astral.sh/uv/install.sh | sh

uv tool install "kaisetsu[gui] @ git+https://github.com/kinjo-tohoku/kaisetsu"
kaisetsu-gui --lang en
```

The command line is `kaisetsu --help` (the GUI is `kaisetsu-gui`).
Update with `uv tool upgrade kaisetsu` ("Check for updates…" only tells you about a new version).
On Linux, Qt needs `libxcb-cursor0`, `libegl1`, `libxkbcommon0` and similar libraries
(Ubuntu: `sudo apt install libxcb-cursor0 libegl1 libxkbcommon0`).

## Development version (from source)

```bash
git clone https://github.com/kinjo-tohoku/kaisetsu
cd kaisetsu
uv sync --extra gui
uv run kaisetsu-gui --lang en
```

## Requirements

- Windows 10/11, 64-bit (installer). macOS and Linux through Python.
- 4 GB of memory or more. Large MEM grids (for example 0.05 Å spacing) need 8 GB or more.
- Disk space: about 500 MB.

## Troubleshooting

- It does not start: uninstall and install again. If that does not help, run
  `%LOCALAPPDATA%\Programs\kaisetsu\kaisetsu.exe` from a Command Prompt and paste the messages into an
  issue (<https://github.com/kinjo-tohoku/kaisetsu/issues>).
- Japanese text appears as boxes (□): the Japanese parts of the interface need a Japanese font. Check that
  the Japanese language pack is installed in Windows "Settings → Time & language → Language & region".
