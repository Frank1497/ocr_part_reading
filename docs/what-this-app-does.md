# What this app does

Part reading is one local page. It does not send the picture to a server on the internet. The reader stays on the CPU.

Open http://127.0.0.1:8765. The title on the page is **Part reading**.

## Photo or camera

**Photo** takes a file from this computer. **Camera** connects a Baumer camera by a typed IP, by GigE discovery, or by USB discovery. The live picture is a JPEG preview. A green light means frames are arriving. A red light means the camera is not sending frames.

Baumer Camera Explorer must be closed before this app can open a USB camera. USB gives the camera to one program at a time.

## Draw region

Drag on the picture to add a region. Drag again to add another, up to 12. **Clear region** removes the last one. **Rotate left** and **Rotate right** turn the picture. These white regions are the ones that get read.

**Read region** runs two steps on each reading region:

1. PaddleOCR reads the text. The models are `PP-OCRv4_mobile_det` and `en_PP-OCRv5_mobile_rec`, on CPU, with the long side of detection capped at 640.
2. The same crop is scanned for a QR code and a Data Matrix symbol.

The time under the list is the total. A tight region around one line is the fast case. A whole busy picture, or a cloth pattern around the part, adds a box for every line and takes longer.

## Feature extractor

**Feature extractor** is a separate tool. Draw its zones on the picture. Those zones are amber. They are used only to find the same part again. They are not sent to OCR, QR, or Data Matrix.

Save a profile with a name. Each saved profile has its own **Apply** button. Choosing a new photo does not start a profile. After you click **Apply** on a profile, that profile draws its regions at the orientation it finds. The next photo, and every new camera frame, uses that applied profile until you press **Stop** on its row or **Stop extractor**.

Reading regions that were saved with the profile move with it and can be scanned. Amber extractor zones stay out of the scan.

## What a read returns

The reading list shows the text lines, then `QR:` or `Data Matrix:` when a symbol is found. Several regions are grouped. A marked sheet shows where the words were found. **Copy** copies the list.
