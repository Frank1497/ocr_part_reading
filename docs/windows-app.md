# How to make the Windows app

The Windows app is a small window that starts the same Python page and opens it in Edge. The source of that window is `launcher/Program.cs`. A second launcher, `launcher/ProgramLive.cs`, is the same idea and was kept beside it.

The shipped folder is not this source tree. It is a folder named `PartReading` that contains a private Python runtime, the page, and the Baumer neoAPI files.

## Layout the exe expects

Put `PartReading.exe` in the `PartReading` folder. Next to it the launcher looks for:

- `runtime\python.exe`
- `scripts\ocr_ui.py`
- `runtime\Lib\site-packages\neoapi\bgapi2_usb.cti` and `bgapi2_gige.cti`
- `cache\` for the PaddleOCR models

If `runtime\python.exe` and `scripts\ocr_ui.py` are both there, the exe starts that Python and does not use WSL. It sets:

- `PADDLE_PDX_CACHE_HOME` to `PartReading\cache`
- `PYTHONUNBUFFERED` to `1`
- `GENICAM_GENTL64_PATH` to the bundled `neoapi` folder

If those two files are missing, the exe falls back to WSL Ubuntu and `.venv-paddle`, which is only for this development PC.

## Build the exe

From a command prompt, in the `launcher` folder, compile with the .NET Framework C# compiler that is already on Windows:

```bat
C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /target:winexe /r:System.Windows.Forms.dll /out:PartReading.exe Program.cs
```

`/target:winexe` makes a window, not a console. Copy `PartReading.exe` into the `PartReading` folder. Quit any running Part reading first, or the exe file stays locked.

`ProgramLive.cs` builds the same way to `PartReadingLive.exe`. Both launch `scripts\ocr_ui.py` on port 8765. Quit stops only the process that exe started.

## What has to be inside the portable folder

The runtime is a Windows embeddable Python with the packages already installed:

- `paddleocr` and `paddlepaddle` CPU
- `opencv-python` (the bench uses 4.10)
- `pillow`, `numpy`
- `zxing-cpp` for QR and Data Matrix
- `baumer_neoapi` 1.5.0, including `bgapi2_usb.cti` and `bgapi2_gige.cti`

Copy `scripts\` and `camera_bench\` from this source tree into that folder when the page changes. The models download into `cache\` the first time the reader starts, and should stay there so the camera laptop does not need to download them again.

## Run it

Double-click `PartReading.exe`. The small window says the bench is starting. When `http://127.0.0.1:8765/api/health` reports the reader ready, Edge opens the page in an app window. Quit closes the Python process this exe started.

On the camera PC, close Baumer Camera Explorer before **Find USB**. The app prefers the Camera Explorer producer at `C:\Program Files\Baumer Camera Explorer` when `bgapi2_usb.cti` is there, because that is the driver that matches the installed USB package.
