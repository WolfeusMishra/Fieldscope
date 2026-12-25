# Fieldscope and EagleOne

**Free to use · Proprietary software.** You may use the app and its authorized releases at no charge. All rights to the original code and project materials are reserved. See the [license](LICENSE).

Fieldscope is a browser camera interface for object detection and tracking. EagleOne is its local inference engine, built on pretrained Darknet YOLOv3 and OpenCV DNN. It uses the original 80 COCO class labels. The model has not been retrained.

## Run EagleOne on localhost

From the root of this repository, use Python 3.10 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python server.py
```

On Windows, use `.venv\Scripts\activate` instead of the `source` command. The first launch downloads the 248 MB weights file from the URL in `Yolo/Download yolov3.weights.txt`. You can also place a copy of `yolov3.weights` inside `Yolo/` before launching. The server reuses the file on later runs.

Open [http://localhost:8000](http://localhost:8000), click **Connect camera**, allow access, and click **Start tracking**. Use `python server.py --port 8001` if port 8000 is busy. The server binds to the loopback interface. Camera frames are sent only to that local process and are handled in memory.

| File | Purpose |
| --- | --- |
| `EagleOne.py` | Loads YOLOv3, runs inference, and removes overlapping duplicate boxes |
| `server.py` | Serves the UI, downloads weights, and exposes the local inference endpoint |
| `Yolo/yolov3.cfg` | Darknet model configuration |
| `Yolo/coco.names` | COCO class names in model order |
| `Yolo/Download yolov3.weights.txt` | Official pretrained weights URL |
| `app.js` | Camera controls, detection overlays, and session tracking IDs |

The configuration and labels come from [Darknet](https://github.com/pjreddie/darknet). The original project folder contained empty placeholders for the configuration, labels, and notebook, so this repository uses the upstream configuration and labels and implements inference in Python.

The [GitHub Pages demo](https://wolfeusmishra.github.io/Fieldscope/) uses COCO-SSD in the browser because static hosting cannot run the EagleOne Python server. Track IDs can change when objects overlap, leave view, or move quickly.
