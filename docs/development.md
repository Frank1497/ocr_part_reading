# How development was done

The work stays in this folder: `VISION/Projects/RnD/ocr` on Ubuntu 22.04 under WSL. The page that people use is Windows-only at run time, because the Baumer camera, the packaged Python, and the exe all live on Windows. Source edits are made here, then copied into `PartReading` on the Windows side before a camera PC can see them.

The bench that is running on the development PC is `C:\Users\frank\PartReading`. It listens on port 8765. The camera laptop receives a copy of that folder, not this WSL tree.

## Reader

PaddleOCR is the text reader. It stays on the CPU. The GPU in the laptops is not used.

The first useful setting was the medium PP-OCRv6 pair. A full label was correct enough and slow, around a few seconds. The current pair is the small detector `PP-OCRv4_mobile_det` and the English recognizer `en_PP-OCRv5_mobile_rec`, four CPU threads, oneDNN on, detection long side 640. On the development Ryzen that keeps a short part-number region under a second. A whole brochure, or a patterned cloth around the label, still takes several seconds because every detected line is recognized.

Photos from the phone needed an EXIF turn before reading. OpenCV ignores that turn, so the page uses Pillow `exif_transpose`. The reader is given a BGR image so it does not spend time re-encoding JPEG.

QR and Data Matrix were added with `zxing-cpp`. They run on the same crop after the text read. The reported time includes both.

## Camera

The camera path is Baumer neoAPI 1.5.0, not a separate grabber process. An early subprocess grabber exited immediately and was left unused. The page opens the camera in the same Python process.

USB discovery has to accept the transport name `U3V`. A filter that only looked for the letters "USB" missed the camera. The live view once logged a picture and then the page stayed on "Opening" because a status call tried to take a lock it already held. That call was moved outside the lock.

GigE uses the same live view as USB. Typed IP still works. Packet-size setup runs only for GigE and IP, not for USB.

The production camera discussed for the line is 1.5 MP. The lab camera used in the screenshots is a VCXU.2-57C over USB.

## Feature extractor

OpenCV ORB follows a saved part. The match is made on a grayscale copy. The color picture stays in color for the page and for OCR.

Zones drawn under **Feature extractor** are amber and are not scanned. Regions drawn under **Draw region** are the ones that are read. A saved profile is applied on purpose. After that, a new photo and each new camera frame use that profile until it is stopped. Apply draws the regions at the orientation the match found.

## Windows package

`launcher/Program.cs` is compiled with `csc.exe` into `PartReading.exe`. The exe starts `runtime\python.exe scripts\ocr_ui.py`, sets the Paddle cache and the neoAPI producer path, then opens Edge. Versions were packed as zip files of the `PartReading` folder for the camera laptop. Those zips are large because they contain the Python runtime and the wheels. They are not part of this source tree.

## What was measured

On the development Ryzen 9, a short part line with the small CPU models is a few tenths of a second. On a Ryzen 5 4600H with 8 GB, a full camera frame of a brochure was several seconds, a 965 by 751 region of that page was 3.89 s, and a short band of a few lines was 1.21 s. The time follows the number of lines, not only the pixel size.

Three cameras at once need one reader copy each. One shared PaddleOCR object is not called from three threads. The IPC note from that discussion is a Windows PC with an Intel Core i5 12th gen or newer, at least four performance cores, 16 GB RAM, a 512 GB SSD, one Gigabit LAN into a 5-port switch, and Wi-Fi for remote use. No GPU.
